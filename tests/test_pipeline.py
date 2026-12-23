"""
DocuForge AI - Production Pipeline Test Suite
Tests triage, preprocessing, layout analysis, NLP checksums, healing, and end-to-end pipeline.
"""

from pathlib import Path
import pytest
from app.models.document import BoundingBox, OCRLine
from app.core.triage import DocumentTriageEngine
from app.core.nlp_engine import DocumentNLPEngine
from app.core.sequence_healer import SequenceHealerEngine
from app.core.layout_engine import SpatialLayoutEngine
from app.core.pipeline import DocuForgePipeline


def test_gstin_checksum_validation():
    # Valid GSTIN: 27AABCB1518L1ZS (Maharashtra, Tata Consultancy Services Ltd)
    # Check Mod 11,10 algorithm
    valid_gstin = "27AABCB1518L1ZS"
    is_valid, reason = DocumentNLPEngine.validate_gstin_checksum(valid_gstin)
    assert is_valid is True
    assert reason is None

    # Invalid GSTIN (tampered checksum digit)
    invalid_gstin = "27AABCB1518L1Z9"
    is_valid, reason = DocumentNLPEngine.validate_gstin_checksum(invalid_gstin)
    assert is_valid is False
    assert "Checksum mismatch" in reason


def test_sequence_healer_hyphenated_words():
    healer = SequenceHealerEngine()
    line1 = OCRLine(
        text="Docu-",
        confidence=0.95,
        bbox=BoundingBox(x1=10, y1=10, x2=50, y2=25),
        page=1,
        line_index=0
    )
    line2 = OCRLine(
        text="Forge",
        confidence=0.97,
        bbox=BoundingBox(x1=10, y1=26, x2=50, y2=40),
        page=1,
        line_index=1
    )

    healed_lines, records = healer.heal_lines([line1, line2])
    assert len(healed_lines) == 1
    assert healed_lines[0].text == "DocuForge"
    assert len(records) >= 1
    assert records[0].action == "broken_word_healed"


def test_sequence_healer_deduplication():
    healer = SequenceHealerEngine()
    # Two overlapping boxes with similar text
    box1 = BoundingBox(x1=100, y1=100, x2=200, y2=130)
    box2 = BoundingBox(x1=102, y1=101, x2=201, y2=131)

    line1 = OCRLine(text="TOTAL AMOUNT: INR 5000", confidence=0.85, bbox=box1, page=1, line_index=0)
    line2 = OCRLine(text="TOTAL AMOUNT: INR 5000", confidence=0.95, bbox=box2, page=1, line_index=1)

    healed_lines, records = healer.heal_lines([line1, line2])
    assert len(healed_lines) == 1
    assert healed_lines[0].confidence == 0.95  # Retained higher confidence detection


def test_spatial_layout_reading_order():
    layout = SpatialLayoutEngine()
    # Simulated multi-column invoice: Col 1 (left) and Col 2 (right)
    col1_l1 = OCRLine(text="Vendor Details", confidence=0.99, bbox=BoundingBox(10, 10, 80, 25), page=1, line_index=0)
    col1_l2 = OCRLine(text="Bangalore, India", confidence=0.99, bbox=BoundingBox(10, 30, 80, 45), page=1, line_index=1)

    col2_l1 = OCRLine(text="Invoice #9021", confidence=0.99, bbox=BoundingBox(120, 10, 190, 25), page=1, line_index=2)
    col2_l2 = OCRLine(text="Date: 26/09/2026", confidence=0.99, bbox=BoundingBox(120, 30, 190, 45), page=1, line_index=3)

    # Scrambled input order
    input_lines = [col2_l2, col1_l1, col2_l1, col1_l2]
    sorted_lines = layout.sort_reading_order(input_lines)
    assert len(sorted_lines) == 4
    # All indices should be ordered sequentially 0..3
    assert [l.reading_order_idx for l in sorted_lines] == [0, 1, 2, 3]


def test_end_to_end_pipeline():
    sample_pdf = Path(r"..\DocuForge_AI_Production_Plan.pdf")
    if not sample_pdf.exists():
        pytest.skip("Sample production plan PDF not found in parent directory")

    pipeline = DocuForgePipeline()
    res = pipeline.process(sample_pdf)

    assert res.doc_type == "digital_pdf"
    assert res.page_count > 0
    assert len(res.entities) > 0
    assert len(res.tables) > 0
    assert res.quality_score > 0.90
    assert len(res.universal_markdown) > 500
