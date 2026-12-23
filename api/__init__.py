"""Universal AI Document Intelligence Platform — REST API Service."""

from api.schemas import (
    APIStatus,
    BaseAPIResponse,
    HealthResponse,
    ProcessDocumentRequest,
    ProcessDocumentResponse,
    ValidateDocumentRequest,
    ValidateDocumentResponse,
    ReviewCorrectionRequest,
    ReviewActionResponse,
    GraphQueryRequest,
    RAGQueryRequest,
    RAGQueryResponse,
)
from api.router import APIRouter
from api.app import DocuForgeAPIApp

__all__ = [
    "APIStatus",
    "BaseAPIResponse",
    "HealthResponse",
    "ProcessDocumentRequest",
    "ProcessDocumentResponse",
    "ValidateDocumentRequest",
    "ValidateDocumentResponse",
    "ReviewCorrectionRequest",
    "ReviewActionResponse",
    "GraphQueryRequest",
    "RAGQueryRequest",
    "RAGQueryResponse",
    "APIRouter",
    "DocuForgeAPIApp",
]
