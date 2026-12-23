"""
Universal AI Document Intelligence Platform — Phase 8 Hardened Identity Reconciliation Test Suite
Tests:
1. Distinct Root Separation (Ramesh vs Suresh -> 0.0, Manasa vs Manasaiah -> 0.0)
2. Compound Token Ungluing and Initial Expansion Guardrails
3. Contractual Pointer Governance (As given in POI attached requires valid attachment)
4. Decoupled Checksum Validation from Document Authenticity
5. Field-Level Discrepancy Hard-Stop (Confirmed conflict halts auto-approval)
6. Out-of-Distribution (OOD) Layout Detection & Conformal Abstention
7. Semantic Knowledge Graph Provenance & Cross-Document Linkage
8. DPDP / UIDAI Statutory Privacy Redaction
"""

import pytest
from validation.telecom_reconciliation import (
    SyncMatchLevel,
    multi_scale_token_match,
    match_compound_or_split_tokens,
    compare_names,
    reconcile_form_and_proof,
    is_form_label_noise,
    is_poi_contractual_pointer,
)
from classification.ml_classifier import MachineLearningClassifier
from classification.models import DocumentClass, PageClass
from nlp.caf_ner_adapter import TelecomEntityExtractor


class TestDistinctRootSeparation:
    """Verifies that false-positive phonetic or suffix coincidences are strictly rejected."""

    def test_ramesh_vs_suresh_rejected(self):
        score = multi_scale_token_match("RAMESH", "SURESH")
        assert score == 0.0, f"Expected 0.0 for distinct roots RAMESH vs SURESH, got {score}"

    def test_manasa_vs_manasaiah_rejected(self):
        score = multi_scale_token_match("MANASA", "MANASAIAH")
        assert score == 0.0, f"Expected 0.0 for distinct roots MANASA vs MANASAIAH, got {score}"

    def test_kistaiah_vs_krishnaiah_rejected(self):
        score = multi_scale_token_match("KISTAIAH", "KRISHNAIAH")
        assert score == 0.0, f"Expected 0.0 for distinct roots KISTAIAH vs KRISHNAIAH, got {score}"

    def test_single_letter_typo_accepted(self):
        # MURALI vs MURALD (single OCR character substitution on long token)
        score = multi_scale_token_match("MURALI", "MURALD")
        assert score >= 0.80, f"Expected high similarity for single OCR typo, got {score}"


class TestCompoundAndInitialExpansion:
    """Verifies compound token agglutination/splitting and initial expansions."""

    def test_initial_plus_compound_rest(self):
        tokens1 = ["K", "SUSHMALAKSHMI"]
        tokens2 = ["KOTLA", "SUSHMA", "LAKSHMI"]
        score = match_compound_or_split_tokens(tokens1, tokens2)
        assert score >= 0.95, f"Expected >= 0.95 for K SUSHMALAKSHMI vs KOTLA SUSHMA LAKSHMI, got {score}"

    def test_glued_single_token_vs_split_tokens(self):
        tokens1 = ["KSUSHMALAKSHMI"]
        tokens2 = ["KOTLA", "SUSHMA", "LAKSHMI"]
        score = match_compound_or_split_tokens(tokens1, tokens2)
        assert score >= 0.95, f"Expected >= 0.95 for KSUSHMALAKSHMI vs KOTLA SUSHMA LAKSHMI, got {score}"

    def test_mismatched_initial_with_different_surname(self):
        # K REDDY vs KOTLA SHARMA -> surname differs
        level, score, _ = compare_names("K REDDY", "KOTLA SHARMA")
        assert level in (SyncMatchLevel.PARTIAL_MATCH, SyncMatchLevel.DISCREPANCY)
        assert score < 0.70, f"Expected low score for mismatched surname, got {score}"

    def test_subword_head_tail_compound(self):
        tokens1 = ["REMESH"]
        tokens2 = ["RONTALARAMESH"]
        score = match_compound_or_split_tokens(tokens1, tokens2)
        assert score >= 0.88, f"Expected >= 0.88 for REMESH in RONTALARAMESH, got {score}"


class TestContractualPointerGovernance:
    """Verifies that 'As given in POI' pointers require valid proof documents."""

    def test_resolved_pointer_confers_exact_match(self):
        form_data = {"customer_name": "As given in POI attached"}
        proof_data = {
            "cardholder_name": "KOTLA RAMESH",
            "proof_id_number": "987654321012",
            "is_verhoeff_valid": True,
        }
        res = reconcile_form_and_proof(form_data, proof_data)
        cust_res = res["field_reconciliations"]["customer_name"]
        assert cust_res["match_level"] == SyncMatchLevel.EXACT_MATCH.value
        assert cust_res["similarity_score"] == 1.0

    def test_unresolved_pointer_without_proof_name(self):
        form_data = {"customer_name": "As given in POI attached"}
        proof_data = {
            "cardholder_name": None,
            "proof_id_number": None,
            "is_verhoeff_valid": None,
        }
        res = reconcile_form_and_proof(form_data, proof_data)
        cust_res = res["field_reconciliations"]["customer_name"]
        assert cust_res["match_level"] == SyncMatchLevel.INSUFFICIENT_EVIDENCE.value
        assert cust_res["similarity_score"] == 0.50

    def test_pointer_with_checksum_failed_proof(self):
        form_data = {"customer_name": "As given in POI attached"}
        proof_data = {
            "cardholder_name": "KOTLA RAMESH",
            "proof_id_number": "987654321019",
            "is_verhoeff_valid": False,  # Failed Verhoeff
        }
        res = reconcile_form_and_proof(form_data, proof_data)
        cust_res = res["field_reconciliations"]["customer_name"]
        assert cust_res["match_level"] == SyncMatchLevel.DISCREPANCY.value
        assert res["sync_verdict"] == "DISCREPANCY_FLAGGED"
        assert res["is_above_sync_threshold"] is False


class TestDecoupledChecksumValidation:
    """Verifies that mathematical checksum validation is decoupled from physical authenticity."""

    def test_valid_verhoeff_status(self):
        form_data = {"customer_name": "KOTLA RAMESH"}
        proof_data = {
            "cardholder_name": "KOTLA RAMESH",
            "proof_id_number": "987654321012",
            "proof_id_masked": "XXXX-XXXX-1012",
            "is_verhoeff_valid": True,
        }
        res = reconcile_form_and_proof(form_data, proof_data)
        proof_id_res = res["field_reconciliations"]["proof_identifier"]
        assert proof_id_res["checksum_status"] == "VALID_TRANSMISSION_INTEGRITY"
        assert "cryptographic" in proof_id_res["notes"].lower()

    def test_invalid_verhoeff_status(self):
        form_data = {"customer_name": "KOTLA RAMESH"}
        proof_data = {
            "cardholder_name": "KOTLA RAMESH",
            "proof_id_number": "987654321019",
            "is_verhoeff_valid": False,
        }
        res = reconcile_form_and_proof(form_data, proof_data)
        proof_id_res = res["field_reconciliations"]["proof_identifier"]
        assert proof_id_res["checksum_status"] == "INVALID_CHECKSUM"
        assert res["sync_verdict"] == "DISCREPANCY_FLAGGED"


class TestFieldLevelDiscrepancyHardStop:
    """Verifies that confirmed discrepancies on primary fields prevent auto-approval."""

    def test_relative_discrepancy_blocks_auto_approval(self):
        form_data = {
            "customer_name": "KOTLA RAMESH",
            "father_or_husband_name": "KUMAR",  # Conflicting father name
            "door_or_house_no": "1-2-3",
            "pincode": "500001",
        }
        proof_data = {
            "cardholder_name": "KOTLA RAMESH",
            "relative_name": "AHMED",  # Completely different family
            "door_or_house_no": "1-2-3",
            "pincode": "500001",
            "proof_id_number": "987654321012",
            "is_verhoeff_valid": True,
        }
        res = reconcile_form_and_proof(form_data, proof_data)
        assert res["has_critical_discrepancy"] is True
        assert res["sync_verdict"] == "DISCREPANCY_FLAGGED"
        assert res["is_above_sync_threshold"] is False


class TestOutOfDistributionDetection:
    """Verifies that unknown and out-of-distribution text triggers conformal abstention."""

    def test_gibberish_and_recipes_detected_as_ood(self):
        classifier = MachineLearningClassifier()
        recipe_text = "Flour sugar eggs butter preheat oven bake chocolate chip cookies at 350 degrees"
        is_ood, entropy, reason = classifier.detect_out_of_distribution(recipe_text)
        assert is_ood is True, f"Expected OOD for baking recipe, got {is_ood} (reason: {reason})"

        result = classifier.classify_text(recipe_text, page_number=1)
        assert result.predicted_document_class == DocumentClass.UNKNOWN_UNSUPPORTED
        assert result.confidence == 0.0

    def test_in_distribution_aadhaar_text(self):
        classifier = MachineLearningClassifier()
        aadhaar_text = "Government of India Unique Identification Authority of India enrollment card"
        is_ood, _, _ = classifier.detect_out_of_distribution(aadhaar_text)
        assert is_ood is False, "Expected in-distribution for Aadhaar text"


class TestKnowledgeGraphProvenance:
    """Verifies semantic cross-document provenance in the knowledge graph."""

    def test_provenance_edges_populated(self):
        entity_payload = {
            "subscriber_details": {"customer_name": "KOTLA RAMESH", "father_or_husband_name": "SOMAIAH"},
            "telecom_identifiers": {"allocated_mobile_number": "9000000012", "sim_iccid": "89910000000000000011"},
            "address_details": {"pincode": "508204"},
            "attached_proof_document": {
                "proof_category": "aadhaar_card",
                "proof_id_masked": "XXXX-XXXX-1012",
                "is_verhoeff_valid": True,
            },
            "retailer_and_distributor_details": {"retailer_name": "SRI SAI MOBILES", "retailer_id": "RET001"},
        }
        entities = TelecomEntityExtractor.extract_telecom_entities(entity_payload)
        kg = TelecomEntityExtractor.build_telecom_knowledge_graph(entities)

        relations = [e["relation"] for e in kg["edges"]]
        assert "CORROBORATES_IDENTITY" in relations
        assert "REFERENCES_ATTACHMENT" in relations
        assert "FAMILY_AFFILIATION" in relations
        assert "ALLOCATED_SUBSCRIPTION" in relations
        assert "ENROLLED_BY_POS_RETAILER" in relations
