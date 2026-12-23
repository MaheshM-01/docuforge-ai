"""
DocuForge AI - Production FastAPI Entry Point
High-throughput multimodal document intelligence API designed for Render deployment.
Hardened for Step 8: Security, Privacy, and Resource Exhaustion Defense.
"""

from contextlib import asynccontextmanager
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path
from fastapi import FastAPI, Request, status, UploadFile, File, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.core.security import (
    validate_upload_file,
    secure_temp_file,
    verify_api_key,
    get_gpu_semaphore,
    install_pii_logger_filter,
    safe_error_message,
    sanitize_filename,
    validate_security_configuration,
)
from app.api.ocr import router as ocr_router
from app.api.extract import router as extract_router
from app.api.classify import router as classify_router
from app.api.validate import router as validate_router
from app.api.export import router as export_router
from app.schemas.responses import HealthResponseSchema

# Configure Structured Logging with PII Sanitization
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("DocuForge.Server")
install_pii_logger_filter()


@asynccontextmanager
async def lifespan(app: FastAPI):
    install_pii_logger_filter()
    logger.info(f"🚀 Booting {settings.APP_NAME} v{settings.APP_VERSION} [{settings.ENVIRONMENT}]")
    validate_security_configuration(settings)
    settings.init_directories()
    yield
    logger.info("🛑 Shutting down DocuForge AI service gracefully.")


# Determine Documentation URLs
docs_url = "/docs" if settings.ENABLE_DOCS else None
redoc_url = "/redoc" if settings.ENABLE_DOCS else None
openapi_url = "/openapi.json" if settings.ENABLE_DOCS else None

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Next-generation Multimodal Document Intelligence Platform. "
        "Provides decoupled layout analysis, reading-order XY-Cut sorting, "
        "2D spatial key-value raycasting, self-healing OCR repair, and Universal Markdown/Tally XML generation."
    ),
    lifespan=lifespan,
    docs_url=docs_url,
    redoc_url=redoc_url,
    openapi_url=openapi_url,
)

# CORS Configuration: Ensure wildcard is not combined with allow_credentials=True
cors_origins = [o for o in settings.CORS_ORIGINS if o != "*"] if settings.CORS_ORIGINS else []
if not cors_origins and not settings.CORS_ORIGINS:
    cors_origins = ["http://localhost:3000", "http://localhost:5173", "http://127.0.0.1:8080"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins if cors_origins else ["*"],
    allow_credentials=True if cors_origins else False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_process_time_and_log(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    process_time = (time.perf_counter() - start_time) * 1000.0
    response.headers["X-Process-Time-Ms"] = f"{process_time:.2f}"
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled Exception on {request.method} {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "error_type": "InternalServerError",
            "message": "An internal error occurred while processing the request.",
            "path": request.url.path,
        },
    )


# Health Check (Always Public)
@app.get("/health", response_model=HealthResponseSchema, tags=["System Health"])
async def health_check():
    return HealthResponseSchema(
        status="healthy",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
        ocr_engine=settings.OCR_ENGINE_TYPE,
    )


# Include Subsystem Routers with API Key Dependency
app.include_router(ocr_router, dependencies=[Depends(verify_api_key)])
app.include_router(extract_router, dependencies=[Depends(verify_api_key)])
app.include_router(classify_router, dependencies=[Depends(verify_api_key)])
app.include_router(validate_router, dependencies=[Depends(verify_api_key)])
app.include_router(export_router, dependencies=[Depends(verify_api_key)])


# Master Universal Document Intelligence Endpoint (POST /api/v1/documents/extract)
@app.post(
    "/api/v1/documents/extract",
    tags=["Universal Document Intelligence"],
    dependencies=[Depends(verify_api_key)]
)
async def extract_universal_document(
    file: UploadFile = File(..., description="Document file to extract (PDF, PNG, JPG, JPEG, BMP, TIFF)")
):
    """
    Master Universal Document Intelligence & Extraction Endpoint.
    Accepts any uploaded document, automatically classifies into one of 13 categories,
    and executes dynamic layout analysis, reading-order XY-Cut sorting, and field-level grounding.
    Guarantees 100% request isolation with zero hardcoded fallbacks.
    """
    from extraction.universal_extractor import UniversalDocumentExtractor
    if not hasattr(app.state, "universal_extractor"):
        app.state.universal_extractor = UniversalDocumentExtractor()

    file_bytes = await file.read()
    clean_filename = sanitize_filename(file.filename)
    validate_upload_file(file_bytes, clean_filename, file.content_type)

    try:
        async with get_gpu_semaphore():
            res = app.state.universal_extractor.process(
                file_bytes=file_bytes,
                filename=clean_filename,
                content_type=file.content_type
            )
        if res.get("status") in ("unsupported_document", "processing_failed"):
            return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content=res)
        return res
    except HTTPException:
        raise
    except Exception as ex:
        logger.error(f"Universal extraction failed: {ex}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Universal extraction failed: {safe_error_message(ex)}"
        )


# Dedicated NVIDIA EGM-4B Visual Grounding Endpoint (POST /api/v1/extract-egm)
@app.post(
    "/api/v1/extract-egm",
    tags=["NVIDIA EGM-4B Visual Grounding"],
    dependencies=[Depends(verify_api_key)]
)
async def extract_with_nvidia_egm(
    file: UploadFile = File(..., description="Uploaded document (PDF, PNG, JPG, JPEG, BMP, TIFF) to process with NVIDIA EGM-4B")
):
    """
    Executes native NVIDIA EGM-4B Visual Grounding, Region Localization,
    lossless physical image cropping, and OCR/HTR engine routing.
    Returns structured fields associated with ground-truth coordinates.
    """
    from extraction.universal_extractor import UniversalDocumentExtractor
    if not hasattr(app.state, "universal_extractor"):
        app.state.universal_extractor = UniversalDocumentExtractor()

    file_bytes = await file.read()
    clean_filename = sanitize_filename(file.filename)
    ext = validate_upload_file(file_bytes, clean_filename, file.content_type)

    import uuid
    import fitz
    import cv2
    import numpy as np

    with secure_temp_file(file_bytes, clean_filename, prefix="docuforge_egm_") as (temp_path, safe_name):
        try:
            pages = []
            if ext == ".pdf":
                try:
                    doc = fitz.open(str(temp_path))
                    if len(doc) == 0:
                        raise ValueError("PDF document contains 0 pages.")
                    if len(doc) > settings.MAX_PDF_PAGES:
                        raise ValueError(f"PDF page count ({len(doc)}) exceeds limit of {settings.MAX_PDF_PAGES}.")
                    from extraction.pdf_raster_utils import try_extract_native_1to1_raster
                    for p_idx in range(len(doc)):
                        page = doc[p_idx]
                        img, _ = try_extract_native_1to1_raster(doc, page)
                        if img is None:
                            pix = page.get_pixmap(dpi=200)
                            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
                            if pix.n == 4:
                                img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
                            elif pix.n == 3:
                                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                            elif pix.n == 1:
                                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                        pages.append((p_idx + 1, img, None))
                    doc.close()
                except Exception as pdf_err:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Corrupted or unreadable PDF: {safe_error_message(pdf_err)}"
                    )
            else:
                img = cv2.imread(str(temp_path))
                if img is None:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Unprocessable or corrupted image file: {safe_name}"
                    )
                pages.append((1, img, None))

            doc_id = f"doc_{uuid.uuid4().hex[:12]}"
            engine = app.state.universal_extractor.egm_engine
            async with get_gpu_semaphore():
                result = engine.process_document_pages(pages, filename=safe_name, doc_id=doc_id)
            return result.model_dump()
        except HTTPException:
            raise
        except Exception as ex:
            logger.error(f"NVIDIA EGM-4B execution failed: {ex}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"NVIDIA EGM-4B execution failed: {safe_error_message(ex)}"
            )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=settings.APP_DEBUG)
