"""
Tests for standalone enterprise KYC API, Evaluation, and Advanced NLP modules.
"""

from pathlib import Path
from enterprise_kyc_extractor.parser import AirtelCAFParser
from enterprise_kyc_extractor.evaluation.metrics import character_error_rate, field_match_score, levenshtein_distance
from enterprise_kyc_extractor.models.registry import get_model_spec, SUPPORTED_LOCAL_MODELS
from enterprise_kyc_extractor.nlp_processor import (
    IndianPhoneticEngine,
    IndianKYCNER,
    CrossEntitySemanticValidator,
    BilingualScriptDetector
)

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


def test_indian_phonetic_engine():
    # Vowel elongation matching
    sim, is_match = IndianPhoneticEngine.compute_phonetic_similarity("PRASAD", "PRASAAD")
    assert is_match is True
    assert sim >= 0.90

    # Aspiration matching
    sim2, is_match2 = IndianPhoneticEngine.compute_phonetic_similarity("ESWARA", "ISHWARA")
    assert is_match2 is True
    assert sim2 >= 0.82


def test_indian_kyc_ner_tagger():
    doc_map = {
        "customer_name": "KANAKA PRASAD VADDADI",
        "father_name": "VADDADI ESWARA RAO",
        "aadhaar_number": "430561792352",
        "allocated_mobile_number": "9676000948",
        "sim_iccid": "89914909900006534350",
        "city": "Visakhapatnam",
        "state": "Andhra Pradesh",
        "pin_code": "530001"
    }
    tags = IndianKYCNER.extract_and_tag_entities(doc_map)
    assert "KANAKA PRASAD VADDADI" in tags["PERSON_NAME"]
    assert "VADDADI ESWARA RAO" in tags["FATHER_NAME"]
    assert "AADHAAR:430561792352" in tags["GOV_ID"]
    assert "9676000948" in tags["PHONE_NUMBER"]
    assert "530001" in tags["POSTAL_PINCODE"]


def test_cross_entity_semantic_validation():
    rel = CrossEntitySemanticValidator.validate_relationships(
        subscriber_name="KANAKA PRASAD VADDADI",
        father_name="VADDADI ESWARA RAO",
        state="Andhra Pradesh",
        circle_code="AP"
    )
    assert rel["paternal_surname_consistency"]["verified"] is True
    assert rel["paternal_surname_consistency"]["shared_family_name"] == "VADDADI"
    assert rel["geographical_circle_alignment"]["is_aligned"] is True


def test_script_coverage_percentages():
    text = "భారతి ఎయిర్‌టెల్ లిమిటెడ్ Bharti Airtel Limited"
    coverage = BilingualScriptDetector.compute_script_coverage(text)
    assert "Telugu (తెలుగు)" in coverage
    assert "Latin (English)" in coverage
    assert coverage["Telugu (తెలుగు)"] > 0.0
    assert coverage["Latin (English)"] > 0.0
