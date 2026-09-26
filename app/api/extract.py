"""
DocuForge AI — Entity Extraction API endpoint.
Week 3 deliverable: NER + regex extraction for Indian document fields.
"""

from fastapi import APIRouter, UploadFile, File

router = APIRouter()


@router.post("/extract")
async def extract_entities(file: UploadFile = File(...)):
    """
    Extract named entities from document.
    
    TODO: Implement in Week 3
    - SpaCy custom NER model
    - Regex rules for GSTIN, PAN, phone, dates, INR amounts
    - Canonical JSON output with evidence (page, bbox, confidence)
    """
    return {
        "status": "not_implemented",
        "message": "Extraction endpoint — Week 3 deliverable",
        "planned_entities": [
            "PERSON", "ORG", "DATE", "MONEY", "GSTIN", "PAN", "EMAIL", "PHONE",
        ],
    }
