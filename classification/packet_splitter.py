"""
Universal AI Document Intelligence Platform — Multi-Document Packet Boundary Detector
Analyzes sequential page classifications to detect document transitions, segment multi-page envelopes,
and partition packets while preserving original page references.
"""

from typing import List, Optional
from classification.models import (
    PageClassificationResult,
    DocumentGroup,
    PacketSeparationResult,
    DocumentClass,
    PageClass,
)
from configs.logging_config import logger


class PacketSplitter:
    """
    Detects boundaries between distinct documents in a multi-page envelope.
    Groups contiguous pages into cohesive document packets.
    """

    def __init__(self):
        logger.info("Initializing Multi-Document PacketSplitter.")

    def separate_packets(
        self,
        page_results: List[PageClassificationResult],
        base_document_id: str = "doc"
    ) -> PacketSeparationResult:
        """
        Partition a sequence of page classification results into logical document packets.
        Preserves original page numbering and records transition boundary indices.
        """
        if not page_results:
            return PacketSeparationResult(
                is_multi_document=False,
                total_pages=0,
                transition_points=[],
                packets=[]
            )

        # Sort pages strictly by page number
        sorted_pages = sorted(page_results, key=lambda p: p.page_number)
        total_pages = len(sorted_pages)

        if total_pages == 1:
            first = sorted_pages[0]
            single_packet = DocumentGroup(
                packet_id=f"{base_document_id}_pkt_1",
                document_class=first.predicted_document_class,
                page_start=first.page_number,
                page_end=first.page_number,
                page_numbers=[first.page_number],
                confidence=first.confidence,
                packet_type_reason=f"Single-page document ({first.predicted_document_class.value})"
            )
            return PacketSeparationResult(
                is_multi_document=False,
                total_pages=1,
                transition_points=[],
                packets=[single_packet]
            )

        packets: List[DocumentGroup] = []
        transition_points: List[int] = []

        current_pages: List[PageClassificationResult] = [sorted_pages[0]]

        for i in range(1, total_pages):
            prev_page = current_pages[-1]
            curr_page = sorted_pages[i]

            is_transition = self._is_boundary_transition(prev_page, curr_page)

            if is_transition:
                # Seal current packet
                transition_points.append(curr_page.page_number)
                packet_idx = len(packets) + 1
                sealed_group = self._build_document_group(
                    packet_id=f"{base_document_id}_pkt_{packet_idx}",
                    pages=current_pages
                )
                packets.append(sealed_group)
                current_pages = [curr_page]
            else:
                current_pages.append(curr_page)

        # Seal final packet
        if current_pages:
            packet_idx = len(packets) + 1
            sealed_group = self._build_document_group(
                packet_id=f"{base_document_id}_pkt_{packet_idx}",
                pages=current_pages
            )
            packets.append(sealed_group)

        is_multi = len(packets) > 1
        logger.info(
            "Packet separation complete: %d pages partitioned into %d packet(s). Multi-document=%s",
            total_pages,
            len(packets),
            is_multi,
        )

        return PacketSeparationResult(
            is_multi_document=is_multi,
            total_pages=total_pages,
            transition_points=transition_points,
            packets=packets,
        )

    def _is_boundary_transition(
        self,
        prev: PageClassificationResult,
        curr: PageClassificationResult
    ) -> bool:
        """
        Evaluate whether the transition between prev page and curr page marks a document boundary.
        """
        # Identity documents are distinct discrete items (e.g. Aadhaar followed by PAN or another ID)
        identity_doc_classes = {
            DocumentClass.AADHAAR_CARD,
            DocumentClass.PAN_CARD,
            DocumentClass.PASSPORT,
            DocumentClass.DRIVING_LICENCE,
        }

        # If previous was an identity document and current is different document class -> Transition
        if prev.predicted_document_class in identity_doc_classes:
            if curr.predicted_document_class != prev.predicted_document_class:
                return True
            # Even if both are marked identity document, check if page class or doc class shifted
            if prev.predicted_document_class != curr.predicted_document_class:
                return True

        # If current is an identity document and previous was an application form or invoice -> Transition
        if curr.predicted_document_class in identity_doc_classes and prev.predicted_document_class not in identity_doc_classes:
            return True

        # If previous was application form and current is Terms & Conditions:
        # Note: In multi-document packets (like Airtel CAF packet), Terms & Conditions or Tariff may be
        # distinct sections or standalone attachments. When page class explicitly shifts to TERMS_AND_CONDITIONS,
        # TARIFF_PRICING, or NOC after an ID or standalone section, detect transition:
        if curr.predicted_page_class in (PageClass.TERMS_AND_CONDITIONS, PageClass.NOC, PageClass.TARIFF_PRICING):
            if prev.predicted_document_class in identity_doc_classes:
                return True
            if prev.predicted_page_class != curr.predicted_page_class and prev.predicted_page_class != PageClass.APPLICATION_FORM:
                return True

        # If document classes differ and neither is UNKNOWN
        if (
            prev.predicted_document_class != DocumentClass.UNKNOWN_UNSUPPORTED
            and curr.predicted_document_class != DocumentClass.UNKNOWN_UNSUPPORTED
            and prev.predicted_document_class != curr.predicted_document_class
        ):
            return True

        # If page classes differ significantly (e.g. APPLICATION_FORM -> IDENTITY_DOCUMENT)
        if (
            prev.predicted_page_class == PageClass.APPLICATION_FORM
            and curr.predicted_page_class in (PageClass.IDENTITY_DOCUMENT, PageClass.NOC, PageClass.BANK_DETAILS)
        ):
            return True

        return False

    def _build_document_group(self, packet_id: str, pages: List[PageClassificationResult]) -> DocumentGroup:
        """Aggregate a contiguous cluster of pages into a single DocumentGroup."""
        page_nums = [p.page_number for p in pages]
        start_page = min(page_nums)
        end_page = max(page_nums)

        # Determine dominant document class among the pages
        doc_class_counts = {}
        for p in pages:
            doc_class_counts[p.predicted_document_class] = doc_class_counts.get(p.predicted_document_class, 0) + 1

        # Prefer non-unknown class if available
        non_unknown = {k: v for k, v in doc_class_counts.items() if k != DocumentClass.UNKNOWN_UNSUPPORTED}
        if non_unknown:
            dominant_class = max(non_unknown.items(), key=lambda x: x[1])[0]
        else:
            dominant_class = max(doc_class_counts.items(), key=lambda x: x[1])[0]

        # Calculate average confidence
        avg_conf = sum(p.confidence for p in pages) / len(pages) if pages else 0.0

        reason = f"Grouped {len(pages)} page(s) ({start_page}..{end_page}) with dominant class {dominant_class.value}"

        return DocumentGroup(
            packet_id=packet_id,
            document_class=dominant_class,
            page_start=start_page,
            page_end=end_page,
            page_numbers=page_nums,
            confidence=round(avg_conf, 3),
            packet_type_reason=reason,
        )
