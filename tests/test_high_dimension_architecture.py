"""
Tests for Universal AI Document Intelligence Platform — High-Dimension Architecture (HDA)
Validates:
  1. High-Dimensional Tensor feature projection (spatial sinusoidal coordinates, linguistic embeddings)
  2. Multi-Evidence Bayesian Joint Confidence Fusion
  3. Statutory Mathematical Checksum & Syntax Calibration (Aadhaar, Voter ID, Mobile TRAI)
  4. Composite High-Dimension Precision >= 98% on clean documents
"""

import pytest
import numpy as np
from nlp.high_dimension_architecture import (
    HighDimensionTensorConfig,
    HighDimensionalFeatureProjector,
    MultiDocumentBayesianFusion,
    StatutoryChecksumCalibrator,
    HighDimensionArchitectureEngine
)


class MockOCRLine:
    def __init__(self, text: str, confidence: float):
        self.text = text
        self.confidence = confidence


def test_spatial_sinusoidal_projection():
    projector = HighDimensionalFeatureProjector()
    bbox = [100.0, 200.0, 500.0, 300.0]
    emb = projector.project_spatial_coordinates(bbox)
    assert emb.shape == (64,)
    assert not np.isnan(emb).any()
    assert np.any(emb != 0)


def test_linguistic_feature_projection():
    projector = HighDimensionalFeatureProjector()
    vec = projector.project_textual_features("RAAVADA SRINIVAS")
    assert vec.shape == (128,)
    assert not np.isnan(vec).any()
    # Length / alpha / upper ratios should be positive
    assert vec[0] > 0
    assert vec[1] > 0
    assert vec[3] > 0


def test_multi_document_bayesian_fusion():
    fusion = MultiDocumentBayesianFusion()
    # Two independent observations of confidence 0.85 and 0.88 with 1.0 similarity
    # 1 - (1 - 0.85) * (1 - 0.88) = 1 - 0.15 * 0.12 = 1 - 0.018 = 0.982
    fused = fusion.fuse_independent_observations(0.85, 0.88, 1.0)
    assert fused >= 0.98
    assert fused < 1.0

    # Single observation fallback
    single = fusion.fuse_independent_observations(0.85, None)
    assert single == 0.85


def test_statutory_mobile_calibration():
    calibrator = StatutoryChecksumCalibrator()
    # Valid 10-digit TRAI mobile starting with 9
    valid, conf = calibrator.calibrate_mobile_number("9000000005")
    assert valid is True
    assert conf >= 0.99

    # Valid with +91
    valid_91, conf_91 = calibrator.calibrate_mobile_number("+919000000005")
    assert valid_91 is True
    assert conf_91 >= 0.99

    # Invalid series (starting with 1)
    invalid, conf_inv = calibrator.calibrate_mobile_number("1234567890")
    assert invalid is False
    assert conf_inv <= 0.50


def test_statutory_proof_calibration_aadhaar():
    calibrator = StatutoryChecksumCalibrator()
    # Aadhaar with valid Verhoeff
    valid, conf = calibrator.calibrate_proof_identity("aadhaar_card", "9000 0000 0010", is_verhoeff_valid=True)
    assert valid is True
    assert conf >= 0.99

    # Aadhaar with invalid Verhoeff
    invalid, conf_inv = calibrator.calibrate_proof_identity("aadhaar_card", "9000 0000 0010", is_verhoeff_valid=False)
    assert invalid is False
    assert conf_inv <= 0.20


def test_statutory_proof_calibration_voter_id():
    calibrator = StatutoryChecksumCalibrator()
    valid, conf = calibrator.calibrate_proof_identity("voter_id_epic", "ABC1234567")
    assert valid is True
    assert conf >= 0.98


def test_high_dimension_architecture_engine_clean_packet():
    engine = HighDimensionArchitectureEngine()

    p0_lines = [
        MockOCRLine("APPLICATION FOR NEW AIRTEL CONNECTION", 0.95),
        MockOCRLine("Name of Applicant: RAAVADA SRINIVAS", 0.88),
        MockOCRLine("Father Name: raavada venkatesh", 0.86),
        MockOCRLine("Mobile No: 9000000005", 0.98),
        MockOCRLine("SIM: 89910000000000000010", 0.92),
    ]

    p1_lines = [
        MockOCRLine("GOVERNMENT OF INDIA", 0.98),
        MockOCRLine("RAAVADA SRINIVAS", 0.91),
        MockOCRLine("S/O raavada venkatesh", 0.89),
        MockOCRLine("Aadhaar No: 9000 0000 0010", 0.95),
    ]

    res = engine.compute_high_dimension_detail_metrics(
        customer_name_form="RAAVADA SRINIVAS",
        customer_name_proof="RAAVADA SRINIVAS",
        relative_name_form="raavada venkatesh",
        relative_name_proof="raavada venkatesh",
        mobile_number="9000000005",
        proof_category="aadhaar_card",
        proof_id_number="9000 0000 0010",
        is_verhoeff_valid=True,
        full_address="Main Road, Ongole, Andhra Pradesh",
        pincode="523286",
        p0_raw_lines=p0_lines,
        p1_raw_lines=p1_lines,
    )

    assert res["decision"] == "AUTO_APPROVED"
    assert len(res["manual_review_reasons"]) == 0
    hda = res["high_dimension_architecture"]
    assert hda["precision_estimate"] >= 0.98
    assert hda["target_precision_achieved"] is True
    assert hda["composite_detail_confidence"] >= 0.95


def test_high_dimension_architecture_engine_tampered_aadhaar():
    engine = HighDimensionArchitectureEngine()

    p0_lines = [MockOCRLine("Customer: Fake Name", 0.85)]
    p1_lines = [MockOCRLine("Aadhaar: 1234 5678 9012", 0.85)]

    res = engine.compute_high_dimension_detail_metrics(
        customer_name_form="Fake Name",
        customer_name_proof="Fake Name",
        relative_name_form="Father",
        relative_name_proof="Father",
        mobile_number="9000000005",
        proof_category="aadhaar_card",
        proof_id_number="1234 5678 9012",
        is_verhoeff_valid=False,  # Failed checksum
        full_address="Some Address",
        pincode="500001",
        p0_raw_lines=p0_lines,
        p1_raw_lines=p1_lines,
    )

    assert res["decision"] == "MANUAL_REVIEW"
    assert any("Verhoeff checksum" in r for r in res["manual_review_reasons"])
