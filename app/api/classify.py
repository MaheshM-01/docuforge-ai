"""
DocuForge AI — Classification API endpoint.
Week 2 deliverable: Document type classification with confidence.
"""

from fastapi import APIRouter, UploadFile, File, HTTPException
import tempfile
import os

router = APIRouter()


@router.post("/classify")
async def classify_document(file: UploadFile = File(...)):
    """
    Classify document type using fine-tuned DistilBERT.
    
    Returns document type (invoice, PO, resume, etc.) with confidence score.
    
    TODO: Implement in Week 2
    - Fine-tune DistilBERT on RVL-CDIP dataset
    - Reduce to 10 Indian-relevant classes
    """
    return {
        "status": "not_implemented",
        "message": "Classification endpoint — Week 2 deliverable",
        "planned_classes": [
            "invoice", "purchase_order", "receipt", "resume", "form",
            "certificate", "bank_statement", "delivery_challan", "gst_notice", "generic",
        ],
    }
