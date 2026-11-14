"""
DocuForge AI - Production FastAPI Entry Point
High-throughput multimodal document intelligence API designed for Render deployment.
"""

from contextlib import asynccontextmanager
import logging
import time
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.api.ocr import router as ocr_router
from app.api.extract import router as extract_router
from app.api.classify import router as classify_router
from app.api.validate import router as validate_router
from app.api.export import router as export_router
from app.schemas.responses import HealthResponseSchema

# Configure Structured Logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("DocuForge.Server")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"🚀 Booting {settings.APP_NAME} v{settings.APP_VERSION} [{settings.ENVIRONMENT}]")
    settings.init_directories()
    yield
    logger.info("🛑 Shutting down DocuForge AI service gracefully.")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Next-generation Multimodal Document Intelligence Platform. "
        "Provides decoupled layout analysis, reading-order XY-Cut sorting, "
        "2D spatial key-value raycasting, self-healing OCR repair, and Universal Markdown/Tally XML generation."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS Configuration for Vercel and local dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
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
            "error_type": type(exc).__name__,
            "message": str(exc),
            "path": request.url.path,
        },
    )


# Health Check
@app.get("/health", response_model=HealthResponseSchema, tags=["System Health"])
async def health_check():
    return HealthResponseSchema(
        status="healthy",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
        ocr_engine=settings.OCR_ENGINE_TYPE,
    )


# Include Subsystem Routers
app.include_router(ocr_router)
app.include_router(extract_router)
app.include_router(classify_router)
app.include_router(validate_router)
app.include_router(export_router)

# Mount Enterprise Telecom KYC Subsystem
from enterprise_kyc_extractor.api import app as kyc_app
app.mount("/kyc", kyc_app)



if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=settings.APP_DEBUG)
