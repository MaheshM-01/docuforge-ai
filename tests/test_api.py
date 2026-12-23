"""
DocuForge AI - FastAPI Endpoint Integration Tests
"""

from pathlib import Path
import pytest
from starlette.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app, raise_server_exceptions=True) as c:
        yield c


def test_health_endpoint(client):
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert data["app_name"] == "DocuForge AI"


def test_validate_endpoint(client):
    payload = {
        "gstin": "27AABCB1518L1ZS",
        "pan": "AABCB1518L",
        "subtotal": 1000.0,
        "tax_amount": 180.0,
        "total_amount": 1180.0
    }
    res = client.post("/v1/validate", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["is_valid"] is True
    assert data["field_results"]["gstin"]["is_valid"] is True
    assert data["field_results"]["pan"]["is_valid"] is True
    assert data["mathematical_balance"]["is_balanced"] is True


def test_validate_endpoint_math_imbalance(client):
    payload = {
        "subtotal": 1000.0,
        "tax_amount": 180.0,
        "total_amount": 1500.0  # Intentional discrepancy
    }
    res = client.post("/v1/validate", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["is_valid"] is False
    assert data["mathematical_balance"]["is_balanced"] is False


def test_classify_endpoint(client):
    sample_pdf = Path(r"..\DocuForge_AI_Production_Plan.pdf")
    if not sample_pdf.exists():
        pytest.skip("Sample PDF not found")

    with open(sample_pdf, "rb") as f:
        res = client.post(
            "/v1/classify",
            files={"file": (sample_pdf.name, f, "application/pdf")}
        )
    assert res.status_code == 200
    data = res.json()
    assert data["doc_type"] == "digital_pdf"
    assert data["page_count"] > 0


def test_export_endpoint_markdown(client):
    sample_pdf = Path(r"..\DocuForge_AI_Production_Plan.pdf")
    if not sample_pdf.exists():
        pytest.skip("Sample PDF not found")

    with open(sample_pdf, "rb") as f:
        res = client.post(
            "/v1/export?format=markdown",
            files={"file": (sample_pdf.name, f, "application/pdf")}
        )
    assert res.status_code == 200
    assert "text/markdown" in res.headers["content-type"]
    assert len(res.text) > 500


def test_export_endpoint_tally_xml(client):
    sample_pdf = Path(r"..\DocuForge_AI_Production_Plan.pdf")
    if not sample_pdf.exists():
        pytest.skip("Sample PDF not found")

    with open(sample_pdf, "rb") as f:
        res = client.post(
            "/v1/export?format=tally_xml",
            files={"file": (sample_pdf.name, f, "application/pdf")}
        )
    assert res.status_code == 200
    assert "application/xml" in res.headers["content-type"]
    assert "<ENVELOPE>" in res.text
