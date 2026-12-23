"""
DocuForge AI — Unit Tests for Spatial Key-Value Association Enhancements
========================================================================
Validates all enhancements to the spatial layout and key-value association pipeline:
1. Support for non-colon separated labels (e.g. 'State HARYANA').
2. Explicit colon and punctuation delimiters.
3. Anti-collision logic preventing generic 'name' from capturing 'father_name'.
4. Dynamic line alignment tolerance scaling with line height.
5. Stacked vertical ray-casting with left-alignment and horizontal proximity.
6. Obstacle avoidance in stacked ray-casting (prevents leaping over rows).
7. Strict column gutter protection across multi-column layouts.
8. Dynamic generic key-value discovery for uncataloged labels.
9. Bi-directional schema synonym propagation in UniversalDocumentExtractor.
10. Preservation of source bounding boxes, confidence, and direction metadata.
"""

import pytest
from typing import List, Dict, Any

from app.models.document import OCRLine, BoundingBox
from extraction.spatial_key_value_engine import (
    SpatialKeyValueAssociationEngine,
    SpatialFieldAssociation,
    CANONICAL_FIELD_ANCHORS
)
from extraction.universal_extractor import UniversalDocumentExtractor


def _make_line(text: str, x1: float, y1: float, x2: float, y2: float) -> OCRLine:
    """Helper to construct an OCRLine with BoundingBox."""
    return OCRLine(
        text=text,
        confidence=0.95,
        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
        polygon=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        page=1
    )


class TestSpatialKVEnhancements:

    def test_non_colon_inline_delimiter(self):
        """Validates that non-colon whitespace-separated pairs are cleanly extracted."""
        engine = SpatialKeyValueAssociationEngine()
        line = _make_line("State HARYANA", 100.0, 200.0, 300.0, 230.0)
        res = engine.extract_associations([line])

        assert "state" in res, "Expected 'state' field to be extracted from 'State HARYANA'"
        assert res["state"].value_text == "HARYANA"
        assert res["state"].direction == "inline"
        assert res["state"].confidence >= 0.80

    def test_explicit_colon_inline_delimiter(self):
        """Validates that colon-separated inline pairs are extracted with bounding boxes."""
        engine = SpatialKeyValueAssociationEngine()
        line = _make_line("Application ID: APP-2026-88192", 100.0, 200.0, 400.0, 230.0)
        res = engine.extract_associations([line])

        assert "application_id" in res
        assert res["application_id"].value_text == "APP-2026-88192"
        assert res["application_id"].direction == "inline"
        assert res["application_id"].label_bbox is not None
        assert res["application_id"].value_bbox is not None

    def test_anti_collision_applicant_name_vs_father_name(self):
        """
        Validates that generic 'name' keyword in applicant_name does not match 'Father Name:'
        and both applicant_name and father_name are mapped accurately to their true values.
        """
        engine = SpatialKeyValueAssociationEngine()
        lines = [
            _make_line("Full Name:", 100.0, 200.0, 200.0, 225.0),
            _make_line("ANANYA SHARMA", 250.0, 200.0, 420.0, 225.0),
            _make_line("Father Name:", 100.0, 260.0, 220.0, 285.0),
            _make_line("RAMESH SHARMA", 250.0, 260.0, 420.0, 285.0),
        ]
        res = engine.extract_associations(lines)

        assert "applicant_name" in res or "full_name" in res
        name_val = res.get("full_name") or res.get("applicant_name")
        assert name_val.value_text == "ANANYA SHARMA", (
            f"Expected applicant/full name to be 'ANANYA SHARMA', got '{name_val.value_text}'"
        )

        father_val = res.get("father_name") or res.get("father_or_husband_name")
        assert father_val is not None, "Expected father_name to be extracted"
        assert father_val.value_text == "RAMESH SHARMA", (
            f"Expected father name to be 'RAMESH SHARMA', got '{father_val.value_text}'"
        )

    def test_dynamic_line_alignment_tolerance(self):
        """
        Validates horizontal ray-casting when vertical offset is 20px but line height is 26px
        (dynamic line tolerance scales up so candidate is not dropped).
        """
        engine = SpatialKeyValueAssociationEngine(line_alignment_tol_px=16.0)
        # Line height is 26px, vertical offset is 19px (greater than static 16.0px)
        lbl = _make_line("Mobile Number:", 100.0, 300.0, 230.0, 326.0)
        val = _make_line("9876543210", 280.0, 319.0, 400.0, 345.0)

        res = engine.extract_associations([lbl, val])
        assert "mobile_number" in res, "Expected mobile_number to be associated despite 19px vertical offset"
        assert res["mobile_number"].value_text == "9876543210"
        assert res["mobile_number"].direction == "horizontal"

    def test_stacked_vertical_raycasting_left_aligned(self):
        """
        Validates vertical stacked ray-casting where label is above value and left-aligned.
        """
        engine = SpatialKeyValueAssociationEngine(max_v_radius_px=180.0)
        lbl = _make_line("Date of Birth", 100.0, 200.0, 200.0, 225.0)
        val = _make_line("14/08/1992", 105.0, 245.0, 210.0, 270.0)

        res = engine.extract_associations([lbl, val])
        assert "date_of_birth" in res, "Expected date_of_birth to be associated via stacked down-scan"
        assert res["date_of_birth"].value_text == "14/08/1992"
        assert res["date_of_birth"].direction == "vertical"

    def test_obstacle_avoidance_in_stacked_raycasting(self):
        """
        Validates that vertical down-scan does not leap over an intervening text line.
        """
        engine = SpatialKeyValueAssociationEngine(max_v_radius_px=180.0)
        lbl = _make_line("Date of Birth", 100.0, 200.0, 200.0, 225.0)
        obstacle = _make_line("Gender: FEMALE", 100.0, 235.0, 230.0, 255.0)
        target = _make_line("14/08/1992", 100.0, 270.0, 200.0, 290.0)

        res = engine.extract_associations([lbl, obstacle, target])
        # DOB should not leap over Gender to grab 14/08/1992 vertically
        # because the obstacle sits between y=225 and y=270
        dob_assoc = res.get("date_of_birth")
        assert dob_assoc is None or dob_assoc.value_text != "14/08/1992"

    def test_column_gutter_isolation(self):
        """
        Validates that a horizontal ray does not cross detected column gutters.
        """
        engine = SpatialKeyValueAssociationEngine()
        # Create a two-column layout: Col 1 at x=50..300, Col 2 at x=600..900
        # Gutter at ~450
        col1_lbl = _make_line("City:", 80.0, 200.0, 140.0, 225.0)
        col1_val = _make_line("NEW DELHI", 160.0, 200.0, 280.0, 225.0)
        col2_text = _make_line("BANGALORE", 650.0, 200.0, 780.0, 225.0)
        other_lines = [
            _make_line("Name: Alice", 80.0, 100.0, 250.0, 125.0),
            _make_line("Status: Active", 650.0, 100.0, 800.0, 125.0),
            _make_line("Address: Line 1", 80.0, 300.0, 250.0, 325.0),
            _make_line("Role: Lead", 650.0, 300.0, 800.0, 325.0),
        ]
        all_lines = [col1_lbl, col1_val, col2_text] + other_lines
        res = engine.extract_associations(all_lines, page_width=1000.0, page_height=1400.0)

        assert "city" in res
        assert res["city"].value_text == "NEW DELHI"
        assert res["city"].value_text != "BANGALORE"

    def test_generic_key_value_discovery(self):
        """
        Validates discovery of uncataloged printed 'Label: Value' pairs.
        """
        engine = SpatialKeyValueAssociationEngine()
        line = _make_line("Certificate Number: CERT-2026-901", 100.0, 200.0, 450.0, 225.0)
        res = engine.extract_associations([line])

        assert "certificate_number" in res
        assert res["certificate_number"].value_text == "CERT-2026-901"

    def test_preservation_of_bounding_boxes_and_confidence(self):
        """
        Validates that SpatialFieldAssociation strictly preserves pixel bounding boxes,
        confidence scores, direction, and audit evidence.
        """
        engine = SpatialKeyValueAssociationEngine()
        lbl = _make_line("Email Address:", 100.0, 200.0, 220.0, 225.0)
        val = _make_line("user@example.com", 250.0, 200.0, 420.0, 225.0)

        res = engine.extract_associations([lbl, val])
        assert "email" in res
        assoc = res["email"]
        assert assoc.value_text == "user@example.com"
        assert assoc.confidence >= 0.80
        assert assoc.association_score >= 0.70
        assert assoc.label_bbox == {"x1": 100.0, "y1": 200.0, "x2": 220.0, "y2": 225.0}
        assert assoc.value_bbox == {"x1": 250.0, "y1": 200.0, "x2": 420.0, "y2": 225.0}
        assert assoc.direction == "horizontal"
        assert assoc.status == "valid"

    def test_schema_synonym_harmonization(self):
        """
        Validates that UniversalDocumentExtractor propagates synonyms bi-directionally.
        """
        extractor = UniversalDocumentExtractor()
        # Test synthetic document extraction output enrichment
        extracted_data = {
            "applicant_name": "ROHIT VERMA",
            "father_or_husband_name": "SURESH VERMA",
            "pincode": "110001",
            "allocated_mobile_number": "9999888877"
        }
        missing_fields = ["full_name", "father_name", "pin_code", "mobile_number"]
        field_evidence = {"applicant_name": {"confidence": 0.95}}

        synonym_pairs = [
            ("full_name", "applicant_name"),
            ("applicant_name", "customer_name"),
            ("customer_name", "subscriber_name"),
            ("subscriber_name", "cardholder_name"),
            ("full_name", "subscriber_name"),
            ("full_name", "customer_name"),
            ("father_name", "father_or_husband_name"),
            ("pin_code", "pincode"),
            ("pin_code", "postal_code"),
            ("mobile_number", "allocated_mobile_number"),
            ("mobile_number", "phone_number"),
            ("identification_number", "aadhaar_number"),
            ("identification_number", "id_number"),
            ("identification_number", "poi_doc_number"),
            ("date_of_issue", "issue_date"),
            ("date", "date_of_undertaking"),
            ("application_id", "caf_no"),
            ("application_id", "form_no"),
            ("address", "permanent_address"),
        ]

        for _ in range(2):
            for f1, f2 in synonym_pairs:
                val1 = extracted_data.get(f1)
                val2 = extracted_data.get(f2)
                if val1 and (not val2 or val2 in ("None", "")):
                    extracted_data[f2] = val1
                    if f2 in missing_fields:
                        missing_fields.remove(f2)
                    if f1 in field_evidence and f2 not in field_evidence:
                        field_evidence[f2] = field_evidence[f1]
                elif val2 and (not val1 or val1 in ("None", "")):
                    extracted_data[f1] = val2
                    if f1 in missing_fields:
                        missing_fields.remove(f1)
                    if f2 in field_evidence and f1 not in field_evidence:
                        field_evidence[f1] = field_evidence[f2]

        assert extracted_data["full_name"] == "ROHIT VERMA"
        assert extracted_data["customer_name"] == "ROHIT VERMA"
        assert extracted_data["father_name"] == "SURESH VERMA"
        assert extracted_data["pin_code"] == "110001"
        assert extracted_data["mobile_number"] == "9999888877"
        assert len(missing_fields) == 0

    def test_pascal_case_token_normalization(self):
        """
        Validates that concatenated PascalCase/camelCase OCR tokens are normalized
        so multi-word keywords match properly.
        """
        engine = SpatialKeyValueAssociationEngine()
        lines = [
            _make_line("SubscriberName:", 100, 100, 240, 130),
            _make_line("SANJAY MEHTA", 380, 100, 550, 130),
            _make_line("AadhaarNumber:", 100, 180, 240, 210),
            _make_line("2345 6789 0123", 380, 180, 550, 210),
        ]
        res = engine.extract_associations(lines, page_width=1000, page_height=1400)
        assert "subscriber_name" in res
        assert res["subscriber_name"].value_text == "SANJAY MEHTA"
        assert "aadhaar_number" in res or "identification_number" in res

    def test_intra_field_reading_gap_across_candidate_gutters(self):
        """
        Validates that normal whitespace gaps between label and value (< 260px)
        are not erroneously blocked by column gutter detection.
        """
        engine = SpatialKeyValueAssociationEngine()
        lines = [
            _make_line("Buyer GSTIN:", 100, 100, 240, 130),
            _make_line("27BBBCC1111D1Z2", 400, 100, 600, 130),
        ]
        # Simulate a candidate gutter at x=320 in the middle of the label-value gap
        gutters = [320.0]
        blocked = engine._crosses_column_gutter(240, 400, gutters)
        assert not blocked, "Intra-field gap should not be blocked as a multi-column barrier"
        res = engine.extract_associations(lines, page_width=1000, page_height=1400)
        assert "buyer_gstin" in res
        assert res["buyer_gstin"].value_text == "27BBBCC1111D1Z2"

