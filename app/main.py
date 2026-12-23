"""
DocuForge AI - Production FastAPI Entry Point
High-throughput multimodal document intelligence API designed for Render deployment.
"""

from contextlib import asynccontextmanager
import logging
from pathlib import Path
import time
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.api.ocr import router as ocr_router
from app.api.extract import router as extract_router
from app.api.classify import router as classify_router
from app.api.validate import router as validate_router
from app.api.export import router as export_router
from app.api.prebook import router as prebook_router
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

# CORS Configuration — strict in production unless explicit origins configured; dev localhost outside production
_configured_origins = [origin for origin in settings.CORS_ORIGINS if origin != "*"]
if settings.ENVIRONMENT.lower() != "production":
    for dev_origin in ("http://localhost:3000", "http://localhost:5173"):
        if dev_origin not in _configured_origins:
            _configured_origins.append(dev_origin)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_configured_origins,
    allow_credentials=bool(_configured_origins),
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key"],
)


@app.middleware("http")
async def add_security_and_timing_headers(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    process_time = (time.perf_counter() - start_time) * 1000.0
    response.headers["X-Process-Time-Ms"] = f"{process_time:.2f}"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "img-src 'self' blob: data:; "
        "font-src 'self' data: https://fonts.gstatic.com; "
        "connect-src 'self'; frame-ancestors 'none'"
    )
    if settings.ENVIRONMENT.lower() == "production":
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled Exception on {request.method} {request.url.path}: {exc}", exc_info=True)
    is_prod = settings.ENVIRONMENT.lower() == "production" and not settings.APP_DEBUG
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "error_type": type(exc).__name__ if not is_prod else "InternalServerError",
            "message": "An internal processing error occurred." if is_prod else str(exc),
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
app.include_router(prebook_router)


# Serve production React/Vite bundle when built into dist/
_DIST_DIR: Path = settings.BASE_DIR / "dist"
if (_DIST_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(_DIST_DIR / "assets")), name="spa-assets")


@app.get("/favicon.ico", include_in_schema=False)
async def favicon_no_content():
    from fastapi import Response
    return Response(status_code=status.HTTP_204_NO_CONTENT)


_RESERVED_PREFIXES = ("v1", "health", "docs", "redoc", "openapi.json")
_STATIC_ASSET_EXTS = {".js", ".css", ".map", ".png", ".jpg", ".jpeg", ".webp", ".svg", ".ico", ".json", ".woff", ".woff2"}


@app.api_route("/{full_path:path}", methods=["GET", "HEAD", "POST", "PUT", "DELETE", "PATCH"], include_in_schema=False)
async def serve_spa_frontend(full_path: str, request: Request):
    head_segment = full_path.split("/", 1)[0]
    if head_segment in _RESERVED_PREFIXES:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
    if request.method not in ("GET", "HEAD"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
    index_file = _DIST_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Frontend bundle not built")
    candidate = (_DIST_DIR / full_path).resolve() if full_path else index_file
    if full_path:
        if candidate.is_file() and candidate.is_relative_to(_DIST_DIR.resolve()):
            return FileResponse(str(candidate))
        if Path(full_path).suffix.lower() in _STATIC_ASSET_EXTS:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Static asset not found")
    return FileResponse(str(index_file))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=settings.APP_DEBUG)
