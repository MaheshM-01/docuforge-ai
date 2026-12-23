"""
DocuForge AI - Domain Models & Data Structures
Production-grade dataclasses representing document geometry, layout hierarchy, and extraction evidence.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class DocumentClassification(str, Enum):
    DIGITAL_PDF = "digital_pdf"
    SCANNED_PDF = "scanned_pdf"
    IMAGE_PDF = "image_pdf"
    TABLE_PDF = "table_pdf"
    PURE_IMAGE = "pure_image"
    DOCX = "docx"
    UNKNOWN = "unknown"


class BlockType(str, Enum):
    PARAGRAPH = "paragraph"
    HEADER = "header"
    KEY_VALUE = "key_value"
    TABLE = "table"
    STAMP_SIGNATURE = "stamp_signature"
    FOOTER = "footer"
    CODE = "code"
    LIST_ITEM = "list_item"


@dataclass
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def to_dict(self) -> Dict[str, float]:
        return {
            "x1": round(self.x1, 2),
            "y1": round(self.y1, 2),
            "x2": round(self.x2, 2),
            "y2": round(self.y2, 2),
        }

    def iou(self, other: "BoundingBox") -> float:
        """Calculate Intersection over Union (IoU) with another bounding box."""
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)

        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0

        inter_area = (ix2 - ix1) * (iy2 - iy1)
        union_area = self.area + other.area - inter_area
        return inter_area / union_area if union_area > 0 else 0.0


@dataclass
class OCRLine:
    text: str
    confidence: float
    bbox: BoundingBox
    polygon: List[List[float]] = field(default_factory=list)
    page: int = 1
    line_index: int = 0
    origin: str = "ocr"  # 'ocr' | 'vector_text'
    reading_order_idx: int = 0
    font_size_pt: Optional[float] = None
    font_height_px: Optional[float] = None
    font_size_category: Optional[str] = None  # 'fine_print' | 'body_text' | 'subheading' | 'heading'

    def compute_font_metrics(self, dpi: int = 150) -> Dict[str, Any]:
        """Calculates precise font/letter size metrics from the bounding box height."""
        h_px = round(float(self.bbox.height), 2)
        if self.font_size_pt is not None:
            pt = round(float(self.font_size_pt), 1)
        else:
            pt = round(h_px * (72.0 / float(dpi)), 1)
            self.font_size_pt = pt

        self.font_height_px = h_px

        if pt <= 8.5:
            cat = "fine_print"
        elif pt <= 13.5:
            cat = "body_text"
        elif pt <= 18.5:
            cat = "subheading"
        else:
            cat = "heading"

        self.font_size_category = cat
        return {
            "font_size_pt": pt,
            "font_height_px": h_px,
            "category": cat
        }


@dataclass
class TableCell:
    row: int
    col: int
    text: str
    bbox: BoundingBox
    confidence: float = 1.0
    is_header: bool = False
    row_span: int = 1
    col_span: int = 1


@dataclass
class TableData:
    page: int
    table_index: int
    bbox: BoundingBox
    rows: int
    cols: int
    headers: List[str]
    cells: List[TableCell]
    data: List[List[str]]
    confidence: float
    extraction_method: str  # 'lattice_vector' | 'stream_heuristic' | 'ocr_clustered'

    def to_markdown(self) -> str:
        """Render table as standard GitHub-Flavored Markdown."""
        if not self.headers and not self.data:
            return ""

        headers = self.headers if self.headers else [f"Col {i+1}" for i in range(self.cols)]
        md_lines = []
        md_lines.append("| " + " | ".join(headers) + " |")
        md_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

        for row in self.data:
            # Pad row if columns are missing
            padded_row = row + [""] * (len(headers) - len(row))
            cleaned_row = [str(c).replace("\n", " ").replace("|", "\\|") for c in padded_row[:len(headers)]]
            md_lines.append("| " + " | ".join(cleaned_row) + " |")

        return "\n".join(md_lines)


@dataclass
class ExtractedEntity:
    entity_type: str  # 'gstin' | 'pan' | 'amount' | 'date' | 'phone' | 'email' | 'invoice_number' | 'hsn_sac' | 'ifsc'
    value: str
    normalized: str
    confidence: float
    source_text: str
    source_line_idx: int
    page: int
    bbox: BoundingBox
    validation_status: Optional[str] = "valid"
    validation_error: Optional[str] = None


@dataclass
class KeyValueAssociation:
    label_text: str
    value_text: str
    label_bbox: BoundingBox
    value_bbox: BoundingBox
    page: int
    confidence: float
    geometric_relation: str  # 'horizontal_right' | 'vertical_down'


@dataclass
class HealingRecord:
    action: str
    details: Dict[str, Any]
    page: int = 1


@dataclass
class DocumentTriageResult:
    doc_type: DocumentClassification
    page_count: int
    has_text_layer: bool
    has_raster_images: bool
    has_vector_lines: bool
    image_coverage_ratio: float
    character_density: float
    needs_ocr: bool
    needs_preprocessing: bool
    needs_table_extraction: bool
    confidence: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PageResult:
    page_number: int
    width: float
    height: float
    lines: List[OCRLine]
    full_text: str
    avg_confidence: float
    line_count: int
    tables: List[TableData] = field(default_factory=list)
    key_values: List[KeyValueAssociation] = field(default_factory=list)
    reading_order_text: str = ""


@dataclass
class PipelineResult:
    filename: str
    doc_type: str
    page_count: int
    triage: DocumentTriageResult
    pages: List[PageResult]
    entities: List[ExtractedEntity]
    tables: List[TableData]
    key_values: List[KeyValueAssociation]
    universal_markdown: str
    healing_records: List[HealingRecord]
    quality_score: float
    confidence_distribution: Dict[str, int]
    pipeline_steps: List[str]
    processing_time_ms: float
    warnings: List[str] = field(default_factory=list)

