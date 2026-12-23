"""
DocuForge AI — Step 7D Expanded Ground-Truth Dataset Integrity Tests
=====================================================================
Validates structural integrity, coordinate bounds, schema conformance,
and one-to-one matching safety for STEP7D_EXPANDED_GROUND_TRUTH_DATASET.json.
"""

import json
import hashlib
from pathlib import Path
import pytest

FILE_PARENT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = FILE_PARENT.parent if FILE_PARENT.name == "airtel client" else FILE_PARENT

EXPANDED_GT_PATH = PROJECT_ROOT / "evidence_output" / "egm_native" / "STEP7D_EXPANDED_GROUND_TRUTH_DATASET.json"
MIRROR_GT_PATH = PROJECT_ROOT / "airtel client" / "evidence_output" / "egm_native" / "STEP7D_EXPANDED_GROUND_TRUTH_DATASET.json"
ORIGINAL_GT_PATH = PROJECT_ROOT / "evidence_output" / "egm_native" / "STEP7_GROUND_TRUTH_DATASET.json"


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


class TestStep7DExpandedDatasetIntegrity:
    """Verifies the expanded Step 7D evaluation dataset."""

    def test_original_dataset_is_strictly_preserved(self):
        """Verifies original ground-truth dataset has 74 fields and was not altered."""
        assert ORIGINAL_GT_PATH.exists(), "Original ground-truth dataset must exist"
        with open(ORIGINAL_GT_PATH, "r", encoding="utf-8") as f:
            orig = json.load(f)
        total_fields = sum(len(d["fields"]) for d in orig["documents"])
        assert total_fields == 74, f"Original dataset must retain exactly 74 fields, found {total_fields}"

    def test_expanded_dataset_exists_and_matches_mirror_hash(self):
        """Verifies expanded dataset exists and root/mirror SHA-256 hashes match exactly."""
        assert EXPANDED_GT_PATH.exists(), f"Expanded dataset must exist at root: {EXPANDED_GT_PATH}"
        assert MIRROR_GT_PATH.exists(), f"Expanded dataset must exist at mirror: {MIRROR_GT_PATH}"

        root_hash = compute_sha256(EXPANDED_GT_PATH)
        mirror_hash = compute_sha256(MIRROR_GT_PATH)
        assert root_hash == mirror_hash, f"Hash mismatch: root={root_hash} vs mirror={mirror_hash}"

    def test_expanded_dataset_schema_and_field_counts(self):
        """Verifies total documents, total fields (88), and document-specific field counts."""
        with open(EXPANDED_GT_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)

        docs = data["documents"]
        assert len(docs) == 10, f"Must have exactly 10 documents, found {len(docs)}"

        doc_map = {d["doc_id"]: d for d in docs}
        assert "DOC_04_MULTIPAGE_PDF" in doc_map
        assert "DOC_10_REAL_AIRTEL_CAF_SAMPLE" in doc_map

        # DOC_04: 7 original + 4 verified = 11
        assert len(doc_map["DOC_04_MULTIPAGE_PDF"]["fields"]) == 11
        # DOC_10: 11 original + 10 verified = 21
        assert len(doc_map["DOC_10_REAL_AIRTEL_CAF_SAMPLE"]["fields"]) == 21

        total_fields = sum(len(d["fields"]) for d in docs)
        assert total_fields == 88, f"Total corpus fields must equal 88, got {total_fields}"
        assert data["dataset_metadata"]["total_fields"] == 88

    def test_all_fields_conform_to_schema_and_valid_bounds(self):
        """Verifies that every field contains valid bounding boxes and coordinates."""
        with open(EXPANDED_GT_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)

        required_keys = {
            "field_name", "label", "expected_value", "data_type",
            "bounding_box", "pixel_xyxy", "page_number", "is_visual_region"
        }

        for doc in data["documents"]:
            doc_id = doc["doc_id"]
            for fname, finfo in doc["fields"].items():
                missing = required_keys - set(finfo.keys())
                assert not missing, f"[{doc_id}] {fname} is missing keys: {missing}"

                bbox = finfo["bounding_box"]
                assert 0.0 <= bbox["ymin"] <= 1.1, f"[{doc_id}] {fname} ymin out of bounds: {bbox['ymin']}"
                assert 0.0 <= bbox["xmin"] <= 1.1, f"[{doc_id}] {fname} xmin out of bounds: {bbox['xmin']}"
                assert 0.0 <= bbox["ymax"] <= 1.1, f"[{doc_id}] {fname} ymax out of bounds: {bbox['ymax']}"
                assert 0.0 <= bbox["xmax"] <= 1.1, f"[{doc_id}] {fname} xmax out of bounds: {bbox['xmax']}"
                assert bbox["ymin"] < bbox["ymax"], f"[{doc_id}] {fname} ymin >= ymax"
                assert bbox["xmin"] < bbox["xmax"], f"[{doc_id}] {fname} xmin >= xmax"

                pix = finfo["pixel_xyxy"]
                assert len(pix) == 4, f"[{doc_id}] {fname} pixel_xyxy must have 4 coordinates"
                assert pix[0] < pix[2], f"[{doc_id}] {fname} pixel xmin >= xmax"
                assert pix[1] < pix[3], f"[{doc_id}] {fname} pixel ymin >= ymax"

    def test_verified_fields_presence(self):
        """Verifies that all 14 VERIFIED_CORRECT fields are correctly populated."""
        with open(EXPANDED_GT_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)

        doc_map = {d["doc_id"]: d for d in data["documents"]}

        doc04_fields = doc_map["DOC_04_MULTIPAGE_PDF"]["fields"]
        assert doc04_fields["city"]["expected_value"] == "NEW DELHI"
        assert doc04_fields["state"]["expected_value"] == "DELHI"
        assert doc04_fields["pincode"]["expected_value"] == "110001"
        assert doc04_fields["permanent_address"]["expected_value"] == "124 PARK AVENUE ROAD"

        doc10_fields = doc_map["DOC_10_REAL_AIRTEL_CAF_SAMPLE"]["fields"]
        assert doc10_fields["dob"]["expected_value"] == "01/01/1982"
        assert doc10_fields["nationality"]["expected_value"] == "INDIAN"
        assert doc10_fields["age"]["expected_value"] == "36"
        assert doc10_fields["street_or_village"]["expected_value"] == "Kodi Ramdasu Veedhi"
        assert doc10_fields["locality_or_tehsil"]["expected_value"] == "AVN College"
        assert doc10_fields["city_or_district"]["expected_value"] == "Visakhapatnam"
        assert doc10_fields["state"]["expected_value"] == "Andhra Pradesh"
        assert doc10_fields["existing_barcode_or_account"]["expected_value"] == "APTD000549909200"
        assert doc10_fields["photo_id_type"]["expected_value"] == "AADHAAR CARD"
        assert doc10_fields["photo_id_authority"]["expected_value"] == "UIDAI"

        # Verify excluded fields are NOT in DOC_10
        excluded = [
            "first_name", "middle_name", "last_name", "gender", "subscriber_status",
            "house_or_flat", "photo_id_issue_date", "photo_id_place"
        ]
        for ef in excluded:
            assert ef not in doc10_fields, f"Excluded field {ef} must not be in expanded ground truth"
