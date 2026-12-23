"""
Universal AI Document Intelligence Platform — High-Precision Document Chunk Indexer
Phase 10 Implementation:
  - Multi-source document chunking (OCR tokens, Key-Value pairs, Extracted Entities, Tables)
  - Deterministic BM25 / token-overlap lexical index with term frequency and IDF
  - Exact phrase and token match scoring
  - Spatial coordinate and page provenance preservation for every chunk
"""

import math
import re
from typing import List, Dict, Any, Optional, Tuple, Set
from collections import Counter

from rag.models import DocumentChunk, SourceType
from nlp.entity_models import Entity, EntityMention
from nlp.graph_models import GraphNode


STOP_WORDS = {
    "what", "is", "the", "of", "and", "to", "in", "for", "on", "a", "an", "at", "by",
    "from", "with", "as", "about", "are", "was", "were", "who", "whom", "which", "where",
    "when", "why", "how", "does", "do", "did", "can", "could", "should", "would", "tell", "me"
}


def _tokenize(text: str) -> List[str]:
    """Splits text into normalized lowercase alphanumeric tokens."""
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


class DocumentIndex:
    """
    In-memory deterministic lexical index for fast, citation-grounded RAG retrieval.
    Computes BM25-style relevance scores across heterogeneous document evidence chunks.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunks: Dict[str, DocumentChunk] = {}
        self.doc_tokens: Dict[str, List[str]] = {}
        self.doc_lengths: Dict[str, int] = {}
        self.inverted_index: Dict[str, Set[str]] = {}  # term -> set of chunk_ids
        self.avg_doc_len: float = 0.0

    def add_chunk(self, chunk: DocumentChunk) -> None:
        """Indexes a single document chunk."""
        self.chunks[chunk.chunk_id] = chunk
        tokens = _tokenize(chunk.content)
        self.doc_tokens[chunk.chunk_id] = tokens
        self.doc_lengths[chunk.chunk_id] = len(tokens)

        for token in tokens:
            self.inverted_index.setdefault(token, set()).add(chunk.chunk_id)

        total_len = sum(self.doc_lengths.values())
        self.avg_doc_len = total_len / len(self.doc_lengths) if self.doc_lengths else 0.0

    def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        for c in chunks:
            self.add_chunk(c)

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_id: Optional[str] = None,
        packet_id: Optional[str] = None,
        source_type: Optional[SourceType] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        """
        Executes BM25 search for the query, returning top_k chunks with normalized scores.
        """
        query_tokens = _tokenize(query)
        if not query_tokens or not self.chunks:
            return []

        meaningful_tokens = [t for t in query_tokens if t not in STOP_WORDS]
        if not meaningful_tokens:
            meaningful_tokens = query_tokens

        num_docs = len(self.chunks)
        scores: Dict[str, float] = Counter()

        for term in set(meaningful_tokens):
            matching_chunk_ids = self.inverted_index.get(term, set())
            if not matching_chunk_ids:
                continue

            df = len(matching_chunk_ids)
            # Standard BM25 IDF
            idf = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)

            for cid in matching_chunk_ids:
                chunk = self.chunks[cid]
                # Filter by document_id, packet_id, source_type if specified
                if document_id and chunk.document_id != document_id:
                    continue
                if packet_id and chunk.packet_id and chunk.packet_id != packet_id:
                    continue
                if source_type and chunk.source_type != source_type:
                    continue

                tf = self.doc_tokens[cid].count(term)
                dl = self.doc_lengths[cid]
                norm_len = dl / self.avg_doc_len if self.avg_doc_len > 0 else 1.0
                
                term_score = idf * (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * norm_len))
                scores[cid] += term_score

        if not scores:
            return []

        # Coverage check and key-matching boost
        final_scores: Dict[str, float] = {}
        for cid, raw_score in scores.items():
            chunk = self.chunks[cid]
            doc_toks = set(self.doc_tokens[cid])
            matched_terms = [t for t in meaningful_tokens if t in doc_toks]
            coverage = len(matched_terms) / len(meaningful_tokens)

            # Strict coverage gate: must cover at least 35% of non-stop query terms
            if coverage < 0.35:
                continue

            score = raw_score
            # Boost if chunk key/field matches query
            chunk_key = str(chunk.metadata.get("key", "")).lower().replace("_", " ")
            if any(t in chunk_key for t in meaningful_tokens):
                score *= 1.4

            # Exact query phrase match boost
            q_clean = " ".join(meaningful_tokens)
            content_clean = " ".join(self.doc_tokens[cid])
            if q_clean in content_clean:
                score *= 1.5

            # Bounded confidence: combination of query coverage and BM25 magnitude
            norm_score = min(1.0, round(coverage * 0.5 + min(1.0, score / 3.0) * 0.5, 4))
            final_scores[cid] = norm_score

        if not final_scores:
            return []

        sorted_cids = sorted(final_scores.keys(), key=lambda c: final_scores[c], reverse=True)
        results: List[Tuple[DocumentChunk, float]] = []

        for cid in sorted_cids[:top_k]:
            results.append((self.chunks[cid], final_scores[cid]))

        return results


class DocumentChunkBuilder:
    """Helper to convert OCR pages, key-value extractions, entities, and tables into DocumentChunks."""

    @staticmethod
    def from_text_lines(
        document_id: str,
        lines: List[Dict[str, Any]],  # each dict: {"text": str, "page_number": int, "bbox": tuple}
        packet_id: Optional[str] = None,
    ) -> List[DocumentChunk]:
        chunks = []
        for i, line in enumerate(lines):
            text = line.get("text", "").strip()
            if not text:
                continue
            chunks.append(
                DocumentChunk(
                    chunk_id=f"chunk_txt_{document_id}_p{line.get('page_number', 1)}_{i}",
                    document_id=document_id,
                    packet_id=packet_id,
                    page_number=line.get("page_number", 1),
                    content=text,
                    source_type=SourceType.OCR_TEXT,
                    bbox=line.get("bbox"),
                )
            )
        return chunks

    @staticmethod
    def from_key_values(
        document_id: str,
        kv_pairs: List[Dict[str, Any]], # {"key": str, "value": str, "page_number": int, "bbox": tuple}
        packet_id: Optional[str] = None,
    ) -> List[DocumentChunk]:
        chunks = []
        for i, kv in enumerate(kv_pairs):
            k = kv.get("key", "").strip()
            v = kv.get("value", "").strip()
            if not k and not v:
                continue
            content = f"{k}: {v}" if k else v
            chunks.append(
                DocumentChunk(
                    chunk_id=f"chunk_kv_{document_id}_p{kv.get('page_number', 1)}_{i}",
                    document_id=document_id,
                    packet_id=packet_id,
                    page_number=kv.get("page_number", 1),
                    content=content,
                    source_type=SourceType.KEY_VALUE,
                    bbox=kv.get("bbox"),
                    metadata={"key": k, "value": v},
                )
            )
        return chunks

    @staticmethod
    def from_entities(
        document_id: str,
        entities: List[Entity],
        packet_id: Optional[str] = None,
    ) -> List[DocumentChunk]:
        chunks = []
        for i, ent in enumerate(entities):
            val_str = str(ent.canonical_value)
            content = f"{ent.entity_type}: {val_str}"
            page = ent.page_provenance[0] if ent.page_provenance else 1
            chunks.append(
                DocumentChunk(
                    chunk_id=f"chunk_ent_{document_id}_{ent.entity_id}_{i}",
                    document_id=document_id,
                    packet_id=packet_id,
                    page_number=page,
                    content=content,
                    source_type=SourceType.ENTITY,
                    bbox=ent.bbox_processed or ent.bbox_original,
                    entity_id=ent.entity_id,
                    metadata={"entity_type": ent.entity_type, "sensitivity": ent.sensitivity_tier.value},
                )
            )
        return chunks

    @staticmethod
    def from_tables(
        document_id: str,
        tables: List[Dict[str, Any]], # {"rows": List[List[str]], "page_number": int, "bbox": tuple}
        packet_id: Optional[str] = None,
    ) -> List[DocumentChunk]:
        chunks = []
        for t_idx, table in enumerate(tables):
            rows = table.get("rows", [])
            page = table.get("page_number", 1)
            bbox = table.get("bbox")
            for r_idx, row in enumerate(rows):
                row_str = " | ".join(str(cell) for cell in row if str(cell).strip())
                if not row_str:
                    continue
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"chunk_tbl_{document_id}_p{page}_t{t_idx}_r{r_idx}",
                        document_id=document_id,
                        packet_id=packet_id,
                        page_number=page,
                        content=f"Table Row: {row_str}",
                        source_type=SourceType.TABLE,
                        bbox=bbox,
                        metadata={"table_index": t_idx, "row_index": r_idx},
                    )
                )
        return chunks
