"""
Tests for standalone enterprise KYC API and Evaluation modules.
"""

from pathlib import Path
from enterprise_kyc_extractor.parser import AirtelCAFParser
from enterprise_kyc_extractor.evaluation.metrics import character_error_rate, field_match_score, levenshtein_distance
from enterprise_kyc_extractor.models.registry import get_model_spec, SUPPORTED_LOCAL_MODELS

def test_metrics_calculation():
    # Exact match
    assert levenshtein_distance("430561792352", "430561792352") == 0
    assert character_error_rate("430561792352", "430561792352") == 0.0
    assert field_match_score("430561792352", "430561792352") == 1.0

    # 1 substitution in 12 chars
    assert levenshtein_distance("430561792352", "430561792353") == 1
    cer = character_error_rate("430561792352", "430561792353")
    assert 0.08 < cer < 0.09


def test_local_model_registry():
    spec = get_model_spec("comb_segmenter")
    assert spec["device"] == "CPU"
    assert "OpenCV" in spec["engine"]

    ocr_spec = get_model_spec("local_ocr_engine")
    assert ocr_spec["cloud_dependent"] is False


def test_standalone_output_directories_exist():
    base_dir = Path(__file__).resolve().parent.parent
    assert (base_dir / "data" / "samples").exists()
    assert (base_dir / "output" / "evidence").exists()
    assert (base_dir / "output" / "json").exists()
    assert (base_dir / "results").exists()
    assert (base_dir / "uploads").exists()

