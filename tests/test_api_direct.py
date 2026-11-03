"""
DocuForge AI - Direct API Route Function Unit Tests
"""

from app.api.validate import validate_document_data
from app.schemas.responses import ValidationRequestSchema


def test_validate_route_direct():
    req = ValidationRequestSchema(
        gstin="27AABCB1518L1ZS",
        pan="AABCB1518L",
        subtotal=2500.0,
        tax_amount=450.0,
        total_amount=2950.0
    )
    res = validate_document_data(req)
    assert res.is_valid is True
    assert res.field_results["gstin"]["is_valid"] is True
    assert res.field_results["pan"]["is_valid"] is True
    assert res.mathematical_balance["is_balanced"] is True


def test_validate_route_direct_invalid_gstin():
    req = ValidationRequestSchema(
        gstin="27AABCB1518L1Z9",  # Bad checksum
        pan="AABCB1518L"
    )
    res = validate_document_data(req)
    assert res.is_valid is False
    assert res.field_results["gstin"]["is_valid"] is False
    assert "Checksum mismatch" in res.field_results["gstin"]["reason"]
