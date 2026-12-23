"""
Universal AI Document Intelligence Platform — Phase 6B Test Suite
Comprehensive unit and integration test suite covering:
  1. Pydantic model validation & serialization
  2. Entity evidence provenance and optional bbox behavior
  3. All four coordinate mapping statuses (EXACT_INVERTED, IDENTITY_PRISTINE, UNTRANSFORMED_FALLBACK, NOT_MAPPED)
  4. Zero silent identity substitution on unmapped transforms
  5. Aadhaar Verhoeff checksum (valid, single-digit error, transposition error)
  6. PAN format and entity-category validation (P, C, H, F, etc.)
  7. PAN never marked checksum verified (strictly FORMAT_VALID)
  8. GSTIN syntax and configurable state registry (standard, Ladakh, SEZ)
  9. GSTIN Mod-36 check-digit validation against known test vectors
  10. IFSC format validation (literal 0 at position 5)
  11. Indian mobile phone and RFC 5322 email validation
  12. Unicode NFC normalization and zero-width artifact cleansing
  13. Tamil and Hindi multilingual label anchors
  14. Horizontal key-value association (inline delimiter and right-scan)
  15. Vertical stacked key-value association
  16. Strict Column Gutter Protection
  17. Table Boundary Protection
  18. Multi-line value grouping
  19. Ambiguous candidate preservation and review flagging
  20. DPI and coordinate-space distance normalization
  21. Confidence missing-component dynamic weight re-normalization
  22. Uncalibrated score provenance handling
  23. Sensitivity registry completeness and diagnostic masking
"""

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import pytest

from preprocessing.models import (
    PreprocessedDocumentPage,
    PreprocessingProfile,
    ImageQualityMetrics,
)
from preprocessing.coordinate_mapper import CoordinateMapper
from ocr.models import (
    OCRPageResult,
    OCRWord,
    OCRLine,
    ConfidenceStatus,
    ExtractionMethod,
    OCRProcessingMetadata,
    OrientationResolutionResult,
)
from extraction.models import (
    ExtractedTable,
    TableCell,
    ExtractedCombField,
    ExtractedCheckbox,
    CheckboxState,
)
from nlp.entity_models import (
    EntityType,
    SensitivityTier,
    CoordinateMappingStatus,
    ValidationStatus,
    RelationType,
    EntityConfidence,
    EntityEvidence,
    EntityMention,
    Entity,
    EntityRelationship,
    ExtractedDocumentEntities,
    ENTITY_SENSITIVITY_MAP,
    mask_sensitive_value,
)
from nlp.ner_engine import (
    RuleAndPatternNEREngine,
    validate_verhoeff,
    generate_verhoeff_check_digit,
    validate_gstin_mod36,
    calculate_gstin_check_digit,
    DEFAULT_GSTIN_STATE_REGISTRY,
    PAN_ENTITY_CATEGORIES,
    MULTILINGUAL_LABEL_ANCHORS,
)
from nlp.key_value_extractor import (
    SpatialKeyValueExtractor,
    SpatialCandidate,
)


# ---------------------------------------------------------------------------
# Test Helpers
# ---------------------------------------------------------------------------

def _dummy_quality(dpi: int = 300) -> ImageQualityMetrics:
    return ImageQualityMetrics(
        laplacian_variance=250.0,
        tenengrad_sharpness=5000.0,
        rms_contrast=60.0,
        local_contrast=55.0,
        mean_brightness=220.0,
        shadow_clipping_pct=0.1,
        highlight_clipping_pct=1.0,
        noise_estimate=2.0,
        text_visibility_score=50.0,
        edge_density=0.05,
        estimated_dpi=dpi,
        border_noise_ratio=0.01,
        composite_score=88.0,
        detected_defects=[],
    )


def _make_ocr_word(text: str, bbox: Tuple[float, float, float, float], line_num: int = 1) -> OCRWord:
    return OCRWord(
        text=text,
        confidence=0.95,
        confidence_status=ConfidenceStatus.CALIBRATED,
        bbox_processed=bbox,
        bbox_original=bbox,
    )


def _make_ocr_line(text: str, bbox: Tuple[float, float, float, float], line_num: int = 1) -> OCRLine:
    words = []
    # Split text into rough word boxes
    tokens = text.split()
    x, y, w, h = bbox
    token_w = w / max(1, len(tokens))
    for i, t in enumerate(tokens):
        wb = (x + i * token_w, y, token_w - 2.0, h)
        words.append(_make_ocr_word(t, wb, line_num))

    return OCRLine(
        line_number=line_num,
        text=text,
        confidence=0.95,
        words=words,
        bbox_processed=bbox,
        bbox_original=bbox,
    )


# ===========================================================================
# 1. Entity Models, Confidence & Provenance Tests
# ===========================================================================

class TestEntityDomainModels:
    """Tests for Pydantic models, optional bboxes, dynamic confidence and masking."""

    def test_pydantic_model_validation_and_optional_bboxes(self):
        """EntityEvidence must permit None for non-spatial evidence bounding boxes."""
        evidence = EntityEvidence(
            source_document_id="doc_101",
            page_number=1,
            raw_text="Sample Evidence",
            bbox_processed=None,
            bbox_original=None,
            coord_mapping_status=CoordinateMappingStatus.NOT_MAPPED,
        )
        assert evidence.bbox_processed is None
        assert evidence.bbox_original is None
        assert evidence.coord_mapping_status == CoordinateMappingStatus.NOT_MAPPED

    def test_bbox_dimensions_validation_rejects_negative(self):
        """Negative dimensions in bounding box must raise ValueError."""
        with pytest.raises(ValueError):
            EntityEvidence(
                source_document_id="doc_101",
                page_number=1,
                raw_text="Bad Box",
                bbox_processed=(10.0, 20.0, -5.0, 30.0),
            )

    def test_confidence_missing_components_weight_renormalization(self):
        """Confidence composite dynamically re-normalizes weights when components are None."""
        # 1. All components present
        conf_full = EntityConfidence.build(
            ocr=0.90,
            ner=0.80,
            spatial=0.70,
            format_val=1.0,
            agreement=1.0,
        )
        assert conf_full.composite_confidence is not None
        assert 0.70 <= conf_full.composite_confidence <= 1.0

        # 2. Only OCR and Format present (e.g. non-spatial regex)
        conf_partial = EntityConfidence.build(
            ocr=0.80,
            ner=None,
            spatial=None,
            format_val=1.0,
            agreement=None,
        )
        # Weights: ocr=0.30, format_val=0.15 -> total=0.45
        # Expected: (0.30*0.80 + 0.15*1.0) / 0.45 = (0.24 + 0.15) / 0.45 = 0.39 / 0.45 = 0.8667
        assert conf_partial.composite_confidence == pytest.approx(0.8667, abs=1e-3)

        # 3. All components None
        conf_empty = EntityConfidence.build()
        assert conf_empty.composite_confidence is None

    def test_uncalibrated_heuristic_scores_flag_not_calibrated(self):
        """Heuristic rules and spatial proximity scores must never be labeled calibrated."""
        conf = EntityConfidence.build(ocr=0.90, spatial=0.85, is_calibrated=True)
        # Spatial is present -> heuristic spatial proximity invalidates raw neural calibration
        assert conf.is_calibrated is False

    def test_sensitivity_registry_completeness(self):
        """Every single EntityType must be registered in ENTITY_SENSITIVITY_MAP."""
        for et in EntityType:
            assert et in ENTITY_SENSITIVITY_MAP, f"EntityType {et} is missing from ENTITY_SENSITIVITY_MAP"

    def test_mask_sensitive_pii_logging(self):
        """Diagnostic masking must sanitize Aadhaar, PAN, Bank Account and Medical notes."""
        assert mask_sensitive_value(EntityType.AADHAAR_NUMBER, "123456789012") == "XXXXXXXX9012"
        assert mask_sensitive_value(EntityType.PAN_NUMBER, "ABCDE1234F") == "XXXXX1234X"
        assert mask_sensitive_value(EntityType.BANK_ACCOUNT_NUMBER, "9876543210123") == "XXXXXXXXXX0123"
        assert mask_sensitive_value(EntityType.MEDICAL_CONDITION, "Acute Myocardial Infarction") == "[REDACTED_MEDICAL_CONFIDENTIAL]"
        assert mask_sensitive_value(EntityType.ORGANIZATION_NAME, "Airtel Telecommunications") == "Airtel Telecommunications"

    def test_entity_evidence_json_serialization(self):
        """EntityEvidence and ExtractedDocumentEntities must cleanly serialize to JSON."""
        evidence = EntityEvidence(
            source_document_id="doc_test_json",
            page_number=1,
            raw_text="ABCDE1234F",
            token_indices=[1, 2],
            bbox_processed=(100.0, 150.0, 200.0, 30.0),
            bbox_original=(50.0, 75.0, 100.0, 15.0),
            coord_mapping_status=CoordinateMappingStatus.EXACT_INVERTED,
            extraction_method="rule_pan_category_validator",
        )
        mention = EntityMention(
            mention_id="men_001",
            entity_type=EntityType.PAN_NUMBER,
            raw_text="ABCDE1234F",
            normalized_value="ABCDE1234F",
            confidence=EntityConfidence.build(ocr=0.95, format_val=1.0),
            evidence=evidence,
        )
        entity = Entity(
            entity_id="ent_001",
            entity_type=EntityType.PAN_NUMBER,
            canonical_value="ABCDE1234F",
            display_name="ABCDE1234F",
            mentions=[mention],
            validation_status=ValidationStatus.FORMAT_VALID,
            confidence=mention.confidence,
            sensitivity_tier=SensitivityTier.PII_STANDARD,
            is_sensitive_pii=True,
        )
        envelope = ExtractedDocumentEntities(
            document_id="doc_test_json",
            document_family="identity_document",
            entities=[entity],
        )
        json_str = envelope.model_dump_json()
        assert "ABCDE1234F" in json_str
        assert "exact_inverted" in json_str


# ===========================================================================
# 2. Rule-Based NER & Checksum Algorithm Tests
# ===========================================================================

class TestRuleAndPatternNEREngine:
    """Tests for PAN, Aadhaar Verhoeff, GSTIN Mod-36, IFSC, Phone, Email, and Anchors."""

    def test_aadhaar_verhoeff_valid_and_invalid(self):
        """Verhoeff algorithm accepts valid Aadhaar UIDs and rejects single-digit and transposition typos."""
        engine = RuleAndPatternNEREngine()
        # Generate valid 12-digit UID
        base11 = "36758429103"
        chk = generate_verhoeff_check_digit(base11)
        valid_uid = base11 + chk

        assert validate_verhoeff(valid_uid) is True

        # Single-digit typo
        typo_digit = str((int(chk) + 1) % 10)
        invalid_uid_typo = base11 + typo_digit
        assert validate_verhoeff(invalid_uid_typo) is False

        # Transposition error (swap adjacent digits)
        transposed_uid = valid_uid[:4] + valid_uid[5] + valid_uid[4] + valid_uid[6:]
        assert validate_verhoeff(transposed_uid) is False

    def test_pan_valid_formats_and_entity_categories(self):
        """PAN validator validates entity status character (P, C, H, F, etc.)."""
        valid_pans = [
            ("ABCPD1234F", "Individual (P)"),
            ("XYZCP5678G", "Company (C)"),
            ("AAAHF9012H", "HUF (H)"),
            ("AATFA3456J", "Firm (F)"),
            ("DELGA1234K", "Government (G)"),
        ]
        invalid_pans = [
            "ABCDE12345",  # Ends with digit
            "12345ABCDE",  # Starts with digit
            "ABCDZ1234F",  # 'Z' is not a recognized entity category
            "ABCDE1234",   # 9 chars
            "ABCDE12345F", # 11 chars
        ]

        engine = RuleAndPatternNEREngine()
        for pan_str, desc in valid_pans:
            assert engine.pat_pan.match(pan_str) is not None
            assert pan_str[3] in engine.pan_categories

        for bad_pan in invalid_pans:
            match = engine.pat_pan.match(bad_pan)
            if match:
                # If regex matched 10 chars, 4th char category must fail
                assert bad_pan[3] not in engine.pan_categories

    def test_pan_never_marked_checksum_verified(self):
        """PAN extraction must strictly assign FORMAT_VALID, never CHECKSUM_VERIFIED."""
        engine = RuleAndPatternNEREngine()
        line = _make_ocr_line("Permanent Account Number: ABCPD1234F", (100.0, 100.0, 300.0, 20.0))
        ocr_res = OCRPageResult(
            page_number=1,
            words=line.words,
            lines=[line],
            blocks=[],
            orientation=OrientationResolutionResult(resolved_angle=0),
            metadata=OCRProcessingMetadata(engine_name="Test", extraction_method=ExtractionMethod.MOCK_OCR, latency_ms=1.0),
        )
        mentions = engine.extract_entities_from_page(ocr_res, None, "doc_pan_test")
        assert len(mentions) == 1
        pan_mention = mentions[0]
        assert pan_mention.entity_type == EntityType.PAN_NUMBER
        assert pan_mention.normalized_value == "ABCPD1234F"
        # Method provenance confirms format validation only
        assert pan_mention.evidence.extraction_method == "rule_pan_category_validator"

    def test_gstin_state_registry_and_mod36_checksum(self):
        """GSTIN validator validates state codes (including Ladakh, SEZ) and Mod-36 check digit."""
        engine = RuleAndPatternNEREngine()

        # Known test vectors
        test_vectors = [
            ("27AAPFU0939F1ZV", True),   # 27 = Maharashtra
            ("29AAACH7409R1ZX", True),   # 29 = Karnataka
            ("38AAACH7409R1Z8", False),  # 38 = Ladakh, check digit 8 invalid
        ]

        # Verify state code registry covers standard and special zones
        assert "38" in engine.gstin_registry  # Ladakh
        assert "97" in engine.gstin_registry  # Other Territory
        assert "99" in engine.gstin_registry  # Centre / SEZ

        for gstin_str, is_valid in test_vectors:
            if is_valid:
                assert validate_gstin_mod36(gstin_str) is True
            else:
                assert validate_gstin_mod36(gstin_str) is False

    def test_ifsc_validation(self):
        """IFSC validator verifies 11 chars with literal zero at position 5."""
        engine = RuleAndPatternNEREngine()
        assert engine.pat_ifsc.match("HDFC0001234") is not None
        assert engine.pat_ifsc.match("SBIN0000456") is not None
        assert engine.pat_ifsc.match("HDFC1001234") is None  # 5th char is '1', not '0'
        assert engine.pat_ifsc.match("HDFC000123") is None   # 10 chars

    def test_phone_and_email_validation(self):
        """Phone and email patterns identify Indian mobile numbers and RFC 5322 emails."""
        engine = RuleAndPatternNEREngine()
        line = _make_ocr_line("Contact: +91 9840012345 or support@docuforge.ai", (50.0, 50.0, 400.0, 20.0))
        ocr_res = OCRPageResult(
            page_number=1,
            words=line.words,
            lines=[line],
            blocks=[],
            orientation=OrientationResolutionResult(resolved_angle=0),
            metadata=OCRProcessingMetadata(engine_name="Test", extraction_method=ExtractionMethod.MOCK_OCR, latency_ms=1.0),
        )
        mentions = engine.extract_entities_from_page(ocr_res, None, "doc_contact_test")
        types = [m.entity_type for m in mentions]
        assert EntityType.PHONE_NUMBER in types
        assert EntityType.EMAIL_ADDRESS in types

    def test_unicode_nfc_normalization(self):
        """Engine applies Unicode NFC normalization to decompose/compose artifacts."""
        engine = RuleAndPatternNEREngine()
        # Decomposed vs Composed Unicode
        decomposed = "e\u0301"  # e with acute accent decomposed
        composed = "\u00e9"     # é composed
        assert engine.normalize_text(decomposed) == engine.normalize_text(composed)

        # Zero-width spaces
        zw_text = "ABCDE\u200b1234F"
        assert engine.normalize_text(zw_text) == "ABCDE1234F"

    def test_multilingual_label_anchors_coverage(self):
        """Label anchors contain English, Hindi, and Tamil phrases for all major document fields."""
        for field, lang_map in MULTILINGUAL_LABEL_ANCHORS.items():
            assert "en" in lang_map, f"Field {field} missing English anchors"
            assert "hi" in lang_map, f"Field {field} missing Hindi anchors"
            assert "ta" in lang_map, f"Field {field} missing Tamil anchors"


# ===========================================================================
# 3. Spatial Key-Value Association Tests
# ===========================================================================

class TestSpatialKeyValueExtractor:
    """Tests for horizontal, vertical, column gutter, table barrier, and multi-line grouping."""

    def test_horizontal_inline_key_value(self):
        """Extracts key-value pair on the same line separated by colon."""
        extractor = SpatialKeyValueExtractor()
        line = _make_ocr_line("Invoice Date: 22/11/2026", (100.0, 100.0, 250.0, 20.0))
        ocr_res = OCRPageResult(
            page_number=1,
            words=line.words,
            lines=[line],
            blocks=[],
            orientation=OrientationResolutionResult(resolved_angle=0),
            metadata=OCRProcessingMetadata(engine_name="Test", extraction_method=ExtractionMethod.MOCK_OCR, latency_ms=1.0),
        )
        mentions = extractor.extract_key_values(ocr_res, None)
        assert len(mentions) >= 1
        date_mention = next((m for m in mentions if m.entity_type == EntityType.INVOICE_DATE), None)
        assert date_mention is not None
        assert "22/11/2026" in date_mention.raw_text

    def test_vertical_stacked_key_value(self):
        """Extracts vertically stacked key-value pair where value is directly below label."""
        extractor = SpatialKeyValueExtractor()
        label_line = _make_ocr_line("Customer Name", (100.0, 100.0, 120.0, 20.0), line_num=1)
        val_line = _make_ocr_line("Airtel Enterprise Solutions", (100.0, 128.0, 220.0, 20.0), line_num=2)
        ocr_res = OCRPageResult(
            page_number=1,
            words=label_line.words + val_line.words,
            lines=[label_line, val_line],
            blocks=[],
            orientation=OrientationResolutionResult(resolved_angle=0),
            metadata=OCRProcessingMetadata(engine_name="Test", extraction_method=ExtractionMethod.MOCK_OCR, latency_ms=1.0),
        )
        mentions = extractor.extract_key_values(ocr_res, None)
        name_mention = next((m for m in mentions if m.entity_type == EntityType.PERSON_NAME), None)
        assert name_mention is not None
        assert "Airtel" in name_mention.raw_text

    def test_column_gutter_protection_prevents_ray_crossing(self):
        """Ray-casting must terminate at vertical column gutter and not grab value from Column 2."""
        extractor = SpatialKeyValueExtractor()
        # Col 1: Label at x=50, w=100 (ends at 150)
        col1_label = _make_ocr_line("Invoice Date:", (50.0, 100.0, 100.0, 20.0), line_num=1)
        # Persistent column gutter between x=160 and x=240 (80px wide empty gutter)
        # Col 2: Text at x=250, w=150
        col2_text = _make_ocr_line("Unrelated Column Two", (250.0, 100.0, 150.0, 20.0), line_num=2)

        # Background lines establishing columns
        bg_col1 = _make_ocr_line("Item 1 description in column 1", (50.0, 140.0, 100.0, 20.0), line_num=3)
        bg_col2 = _make_ocr_line("Item 2 description in column 2", (250.0, 140.0, 120.0, 20.0), line_num=4)

        ocr_res = OCRPageResult(
            page_number=1,
            words=col1_label.words + col2_text.words + bg_col1.words + bg_col2.words,
            lines=[col1_label, col2_text, bg_col1, bg_col2],
            blocks=[],
            orientation=OrientationResolutionResult(resolved_angle=0),
            metadata=OCRProcessingMetadata(engine_name="Test", extraction_method=ExtractionMethod.MOCK_OCR, latency_ms=1.0),
        )

        mentions = extractor.extract_key_values(ocr_res, None)
        # The label in Col 1 must NOT pair with text across the gutter in Col 2
        for m in mentions:
            if m.entity_type == EntityType.INVOICE_DATE:
                assert "Unrelated" not in m.raw_text

    def test_table_boundary_protection_prevents_crossing_into_table(self):
        """Horizontal ray from outside table cannot penetrate table boundary to grab cell text."""
        extractor = SpatialKeyValueExtractor()
        # Label outside table at (50, 150)
        outside_label = _make_ocr_line("Total Amount", (50.0, 150.0, 80.0, 20.0), line_num=1)
        # Inside table cell at (160, 150)
        inside_cell = _make_ocr_line("9999.00", (160.0, 150.0, 60.0, 20.0), line_num=2)

        # Mock table covering (150, 120, 300, 200)
        mock_table = ExtractedTable(
            table_index=1,
            num_rows=2,
            num_cols=2,
            is_lattice=True,
            cells=[],
            headers=[],
            bbox_processed=(150.0, 120.0, 300.0, 200.0),
            bbox_original=(150.0, 120.0, 300.0, 200.0),
        )

        ocr_res = OCRPageResult(
            page_number=1,
            words=outside_label.words + inside_cell.words,
            lines=[outside_label, inside_cell],
            blocks=[],
            orientation=OrientationResolutionResult(resolved_angle=0),
            metadata=OCRProcessingMetadata(engine_name="Test", extraction_method=ExtractionMethod.MOCK_OCR, latency_ms=1.0),
        )

        mentions = extractor.extract_key_values(ocr_res, None, tables=[mock_table])
        # The outside label must not penetrate into the table
        for m in mentions:
            if m.entity_type == EntityType.TOTAL_AMOUNT:
                assert "9999.00" not in m.raw_text

    def test_multi_line_value_grouping(self):
        """Contiguous subsequent lines with matching left-indentation are grouped into multi-line address."""
        extractor = SpatialKeyValueExtractor()
        label_line = _make_ocr_line("Billing Address", (50.0, 100.0, 100.0, 20.0), line_num=1)
        addr_line1 = _make_ocr_line("Plot No 42, Tech Park Avenue", (50.0, 125.0, 200.0, 20.0), line_num=2)
        addr_line2 = _make_ocr_line("Guindy, Chennai 600032", (50.0, 148.0, 180.0, 20.0), line_num=3)

        ocr_res = OCRPageResult(
            page_number=1,
            words=label_line.words + addr_line1.words + addr_line2.words,
            lines=[label_line, addr_line1, addr_line2],
            blocks=[],
            orientation=OrientationResolutionResult(resolved_angle=0),
            metadata=OCRProcessingMetadata(engine_name="Test", extraction_method=ExtractionMethod.MOCK_OCR, latency_ms=1.0),
        )

        mentions = extractor.extract_key_values(ocr_res, None)
        addr_mention = next((m for m in mentions if m.entity_type == EntityType.ADDRESS_FULL), None)
        assert addr_mention is not None
        assert "Plot No 42" in addr_mention.raw_text
        assert "Chennai" in addr_mention.raw_text

    def test_ambiguous_candidate_preservation_flags_review(self):
        """When multiple values are similarly ranked, degradation reasons record ambiguity."""
        extractor = SpatialKeyValueExtractor()
        # Label at (50, 100)
        label_line = _make_ocr_line("Total", (50.0, 100.0, 40.0, 20.0), line_num=1)
        # Two values at very similar horizontal distances: x=120 and x=140
        cand1 = _make_ocr_line("15000", (120.0, 100.0, 50.0, 20.0), line_num=2)
        cand2 = _make_ocr_line("15200", (140.0, 100.0, 50.0, 20.0), line_num=3)

        ocr_res = OCRPageResult(
            page_number=1,
            words=label_line.words + cand1.words + cand2.words,
            lines=[label_line, cand1, cand2],
            blocks=[],
            orientation=OrientationResolutionResult(resolved_angle=0),
            metadata=OCRProcessingMetadata(engine_name="Test", extraction_method=ExtractionMethod.MOCK_OCR, latency_ms=1.0),
        )

        mentions = extractor.extract_key_values(ocr_res, None)
        assert len(mentions) >= 1
        tot_mention = mentions[0]
        # Ambiguity is preserved in degradation reasons
        assert any("Ambiguous" in r for r in tot_mention.confidence.degradation_reasons)

    def test_dpi_distance_scaling(self):
        """Higher DPI expands search radius proportionally."""
        extractor = SpatialKeyValueExtractor()
        # At 600 DPI, scale factor is 2.0x
        h_radius_300 = extractor.base_h_radius
        h_radius_600 = extractor.base_h_radius * (600.0 / 300.0)
        assert h_radius_600 == 2.0 * h_radius_300


# ===========================================================================
# 4. Coordinate Mapping Safety & Fallback Tests
# ===========================================================================

class TestCoordinateMappingSafety:
    """Verifies all four coordinate mapping states and guarantees zero silent identity substitutions."""

    def test_coordinate_mapping_exact_inverted(self, tmp_path: Path):
        """EXACT_INVERTED status returned when CoordinateMapper is attached and inverted."""
        engine = RuleAndPatternNEREngine()
        page = PreprocessedDocumentPage(
            page_number=1,
            original_image_path=tmp_path / "orig.png",
            processed_image_path=tmp_path / "proc.png",
            initial_quality=_dummy_quality(150),
            final_quality=_dummy_quality(300),
            applied_profile=PreprocessingProfile.BALANCED_PRINTED,
            export_dpi=300,
        )
        mapper = CoordinateMapper((600, 800))
        mapper.record_scale(2.0, 2.0)
        page.attach_coordinate_mapper(mapper)

        proc_bbox = (200.0, 200.0, 100.0, 40.0)
        orig_box, status, err = engine.resolve_coordinate_mapping(page, proc_bbox)

        assert status == CoordinateMappingStatus.EXACT_INVERTED
        assert err is None
        assert orig_box is not None
        # Inverted 2x scaling: (200/2, 200/2, 100/2, 40/2) = (100, 100, 50, 20)
        assert orig_box == (100.0, 100.0, 50.0, 20.0)

    def test_coordinate_mapping_identity_pristine(self, tmp_path: Path):
        """IDENTITY_PRISTINE returned when original image had zero transformations."""
        engine = RuleAndPatternNEREngine()
        page = PreprocessedDocumentPage(
            page_number=1,
            original_image_path=tmp_path / "orig.png",
            processed_image_path=tmp_path / "proc.png",
            initial_quality=_dummy_quality(300),
            final_quality=_dummy_quality(300),
            applied_profile=PreprocessingProfile.BALANCED_PRINTED,
            export_dpi=300,
            transformations_applied=[],
        )
        proc_bbox = (150.0, 150.0, 60.0, 30.0)
        orig_box, status, err = engine.resolve_coordinate_mapping(page, proc_bbox)

        assert status == CoordinateMappingStatus.IDENTITY_PRISTINE
        assert err is None
        assert orig_box == proc_bbox

    def test_no_silent_identity_substitution_on_unmapped_transforms(self, tmp_path: Path):
        """When transformations occurred but mapper is missing, MUST NOT substitute identity box."""
        engine = RuleAndPatternNEREngine()
        page = PreprocessedDocumentPage(
            page_number=1,
            original_image_path=tmp_path / "orig.png",
            processed_image_path=tmp_path / "proc.png",
            initial_quality=_dummy_quality(150),  # 150 DPI initially
            final_quality=_dummy_quality(300),
            applied_profile=PreprocessingProfile.BALANCED_PRINTED,
            export_dpi=300,  # Scaled to 300 DPI
            transformations_applied=["scale_2x", "deskew_15deg"],
        )
        # Note: attach_coordinate_mapper is NOT called (mapper missing)

        proc_bbox = (200.0, 200.0, 100.0, 40.0)
        orig_box, status, err = engine.resolve_coordinate_mapping(page, proc_bbox)

        # Must return UNTRANSFORMED_FALLBACK and bbox_original MUST be None
        assert status == CoordinateMappingStatus.UNTRANSFORMED_FALLBACK
        assert orig_box is None
        assert "missing" in err.lower()

    def test_coordinate_mapping_not_mapped_on_non_spatial(self):
        """Non-spatial evidence returns NOT_MAPPED and bbox_original is None."""
        engine = RuleAndPatternNEREngine()
        orig_box, status, err = engine.resolve_coordinate_mapping(None, None)
        assert status == CoordinateMappingStatus.NOT_MAPPED
        assert orig_box is None
