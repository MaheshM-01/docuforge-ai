"""
DocuForge AI — AI-Powered Document Intelligence Platform
Main FastAPI application entry point.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import ocr, classify, extract, validate, export
from app.config import settings

app = FastAPI(
    title="DocuForge AI",
    description="AI-Powered Document Intelligence Platform — No-LLM Architecture — India-First",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Health check endpoint
@app.get("/health", tags=["System"])
async def health_check():
    """Health check endpoint for monitoring."""
    return {
        "status": "healthy",
        "service": "DocuForge AI",
        "version": "1.0.0",
    }


# Register API routers
app.include_router(ocr.router, prefix="/v1", tags=["OCR"])
app.include_router(classify.router, prefix="/v1", tags=["Classification"])
app.include_router(extract.router, prefix="/v1", tags=["Extraction"])
app.include_router(validate.router, prefix="/v1", tags=["Validation"])
app.include_router(export.router, prefix="/v1", tags=["Export"])
