"""
DocuForge AI - Rule Validation & Arithmetic Reconciliation Endpoint
"""

import re
from fastapi import APIRouter
from app.core.nlp_engine import DocumentNLPEngine
from app.schemas.responses import ValidationRequestSchema, ValidationResultSchema

router = APIRouter(prefix="/v1", tags=["Validation & Verification"])


@router.post("/validate", response_model=ValidationResultSchema)
def validate_document_data(data: ValidationRequestSchema) -> ValidationResultSchema:
    """
    Validates GSTIN (ISO 7064 Mod 11,10), PAN, and reconciles arithmetic:
    subtotal + tax_amount == total_amount.
    """
    field_results = {}
    is_valid = True

    # 1. GSTIN Validation
    if data.gstin:
        valid_gstin, reason = DocumentNLPEngine.validate_gstin_checksum(data.gstin)
        field_results["gstin"] = {
            "value": data.gstin,
            "is_valid": valid_gstin,
            "reason": reason
        }
        if not valid_gstin:
            is_valid = False

    # 2. PAN Validation
    if data.pan:
        valid_pan = bool(re.match(r"^[A-Z]{5}[0-9]{4}[A-Z]{1}$", data.pan.upper()))
        field_results["pan"] = {
            "value": data.pan,
            "is_valid": valid_pan,
            "reason": None if valid_pan else "PAN format must be 5 letters + 4 digits + 1 letter"
        }
        if not valid_pan:
            is_valid = False

    # 3. Arithmetic Reconciliation
    math_balance = None
    if data.subtotal is not None and data.tax_amount is not None and data.total_amount is not None:
        computed_total = round(data.subtotal + data.tax_amount, 2)
        diff = round(abs(computed_total - data.total_amount), 2)
        balanced = diff <= 0.05  # 5 paise rounding tolerance
        math_balance = {
            "subtotal": data.subtotal,
            "tax_amount": data.tax_amount,
            "computed_total": computed_total,
            "provided_total": data.total_amount,
            "discrepancy": diff,
            "is_balanced": balanced
        }
        if not balanced:
            is_valid = False

    return ValidationResultSchema(
        is_valid=is_valid,
        field_results=field_results,
        mathematical_balance=math_balance
    )
