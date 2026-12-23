"""
Integration Tests for Phase 11: Application & REST API Integration
Verifies:
  - System health endpoint
  - Document validation endpoint
  - End-to-end document processing pipeline with auto-review enqueue
  - Human review workflow via REST API: queue listing, field correction, revalidation, approval/rejection
  - Knowledge graph querying and packet synthesis endpoints
  - RAG grounded Q&A endpoint with citations and DPDP PII masking
  - Router 404 and error boundaries
"""

import pytest
from decimal import Decimal
from api.app import DocuForgeAPIApp
from backend.orchestrator import MasterPipelineOrchestrator


@pytest.fixture
def api_app():
    orchestrator = MasterPipelineOrchestrator()
    return DocuForgeAPIApp(orchestrator=orchestrator, auth_enabled=False)


@pytest.fixture
def secured_app():
    from api.auth import AuthManager, Role
    orchestrator = MasterPipelineOrchestrator()
    auth = AuthManager(auth_enabled=True)
    auth.register_key("test-admin-key", "usr_admin_001", Role.ADMIN, "*")
    auth.register_key("test-reviewer-key", "usr_reviewer_001", Role.REVIEWER, "tenant_default")
    auth.register_key("test-viewer-key", "usr_viewer_001", Role.VIEWER, "tenant_default")
    return DocuForgeAPIApp(orchestrator=orchestrator, auth_enabled=True, auth_manager=auth)


def test_health_check_endpoint(api_app):
    """Verifies GET /api/v1/health returns healthy subsystem statuses."""
    status_code, body = api_app.handle_request("GET", "/api/v1/health")

    assert status_code == 200
    assert body["status"] == "success"
    assert body["service_name"] == "DocuForge AI Platform"
    assert "subsystems" in body
    assert body["subsystems"]["validation_engine"] == "healthy"
    assert body["subsystems"]["knowledge_graph"] == "healthy"


def test_validation_evaluate_endpoint(api_app):
    """Verifies POST /api/v1/validation/evaluate executes field & business rules."""
    req_body = {
        "document_id": "inv_test_01",
        "document_type": "invoice",
        "fields": {
            "pan_number": "ABCPS1234F",
            "invoice_number": "INV-100",
            "invoice_date": "2026-05-10",
            "subtotal_amount": "1000.00",
            "tax_amount": "180.00",
            "discount_amount": "0.00",
            "total_amount": "1180.00",
        },
    }
    status_code, body = api_app.handle_request("POST", "/api/v1/validation/evaluate", body=req_body)

    assert status_code == 200
    assert body["status"] == "success"
    assert body["document_id"] == "inv_test_01"
    assert body["decision"] == "pass"
    assert "findings" in body
    assert "statutory_disclaimer" in body


def test_document_process_and_review_lifecycle(api_app):
    """
    Verifies full lifecycle:
      1. Process document with an invalid PAN -> returns fail and creates review task
      2. List review queue -> task is present
      3. Submit field correction -> revalidates and recovers to pass
      4. Approve review task -> status becomes APPROVED
    """
    # 1. Process document with failing PAN
    failing_body = {
        "packet_id": "pkt_proc_001",
        "document_id": "doc_fail_01",
        "document_type": "invoice",
        "extracted_fields": {
            "pan_number": "INVALID_PAN_123",
            "invoice_number": "INV-555",
            "invoice_date": "2026-05-10",
            "subtotal_amount": "500.00",
            "tax_amount": "90.00",
            "total_amount": "590.00",
        },
        "raw_text": "Invoice Number: INV-555\nPAN: INVALID_PAN_123\nTotal: Rs 590.00",
    }
    status_code, body = api_app.handle_request("POST", "/api/v1/documents/process", body=failing_body)

    assert status_code == 200
    assert body["decision"] == "fail"
    review_task_id = body["review_task_id"]
    assert review_task_id is not None

    # 2. Inspect review queue
    q_status, q_body = api_app.handle_request("GET", "/api/v1/review/queue")
    assert q_status == 200
    assert q_body["count"] >= 1
    assert any(t["task_id"] == review_task_id for t in q_body["tasks"])

    # 3. Apply field correction to fix the PAN
    correct_body = {
        "reviewer_id": "senior_reviewer_01",
        "field_name": "pan_number",
        "new_value": "ABCPS1234F",
        "correction_reason": "Corrected OCR misrecognition",
    }
    corr_status, corr_body = api_app.handle_request(
        "POST", f"/api/v1/review/{review_task_id}/correct", body=correct_body
    )
    assert corr_status == 200
    assert corr_body["status"] == "success"
    # Decision should now have recovered to pass
    assert corr_body["updated_decision"] == "pass"

    # 4. Approve task
    appr_status, appr_body = api_app.handle_request(
        "POST", f"/api/v1/review/{review_task_id}/approve", body={"reviewer_id": "senior_reviewer_01"}
    )
    assert appr_status == 200
    assert appr_body["review_status"] == "approved"


def test_graph_endpoints(api_app):
    """Verifies knowledge graph querying and packet synthesis via API."""
    # Process a document to populate the graph
    doc_body = {
        "packet_id": "pkt_graph_001",
        "document_id": "inv_graph_01",
        "document_type": "invoice",
        "extracted_fields": {
            "pan": "ABCPS1234F",
            "total": "12000.00",
        },
    }
    api_app.handle_request("POST", "/api/v1/documents/process", body=doc_body)

    # 1. Query Graph
    query_body = {
        "packet_id": "pkt_graph_001",
        "entity_type": "pan",
    }
    g_status, g_body = api_app.handle_request("POST", "/api/v1/graph/query", body=query_body)
    assert g_status == 200
    assert g_body["count"] >= 1
    assert any(n["canonical_value"] == "ABCPS1234F" for n in g_body["nodes"])

    # 2. Packet Synthesis
    s_status, s_body = api_app.handle_request("GET", "/api/v1/graph/pkt_graph_001/synthesis")
    assert s_status == 200
    assert "report" in s_body
    assert s_body["report"]["packet_id"] == "pkt_graph_001"
    assert s_body["report"]["document_count"] >= 1


def test_rag_query_endpoint(api_app):
    """Verifies RAG document question answering and DPDP masking via API."""
    # Process document containing Aadhaar
    doc_body = {
        "packet_id": "pkt_rag_001",
        "document_id": "aadhaar_doc_01",
        "document_type": "aadhaar_card",
        "extracted_fields": {
            "Aadhaar Number": "1234 5678 9012",
            "Holder Name": "Rohan Verma",
        },
    }
    api_app.handle_request("POST", "/api/v1/documents/process", body=doc_body)

    # Query RAG
    rag_body = {
        "query": "What is the Aadhaar number of Rohan Verma?",
        "packet_id": "pkt_rag_001",
    }
    r_status, r_body = api_app.handle_request("POST", "/api/v1/rag/query", body=rag_body)

    assert r_status == 200
    assert r_body["grounding_status"] in ("grounded", "partial")
    # DPDP masked answer must obscure first 8 digits
    assert "XXXXXXXX9012" in r_body["masked_answer"]
    assert "1234 5678 9012" not in r_body["masked_answer"]
    assert len(r_body["citations"]) >= 1


def test_api_404_handling(api_app):
    """Verifies structured error response for unmapped routes."""
    status_code, body = api_app.handle_request("GET", "/api/v1/unknown_resource")
    assert status_code == 404
    assert body["status"] == "error"
    assert "Resource not found" in body["message"]


# =========================================================================
# Authentication, RBAC & Multi-Tenant Isolation Tests
# =========================================================================

def test_health_check_public_without_auth(secured_app):
    """Health check must remain accessible publicly without any credentials."""
    status_code, body = secured_app.handle_request("GET", "/api/v1/health")
    assert status_code == 200
    assert body["status"] == "success"


def test_secured_endpoint_missing_token_returns_401(secured_app):
    """Secured endpoint with no auth headers must return 401 Unauthorized."""
    status_code, body = secured_app.handle_request(
        "POST",
        "/api/v1/documents/process",
        body={"document_id": "doc_1", "document_type": "invoice", "fields": {}},
    )
    assert status_code == 401
    assert body["status"] == "error"
    assert "Missing authentication" in body["message"]


def test_secured_endpoint_invalid_token_returns_401(secured_app):
    """Secured endpoint with bogus token must return 401 Unauthorized."""
    status_code, body = secured_app.handle_request(
        "POST",
        "/api/v1/documents/process",
        body={"document_id": "doc_1", "document_type": "invoice", "fields": {}},
        headers={"Authorization": "Bearer totally_bogus_token"},
    )
    assert status_code == 401
    assert body["status"] == "error"
    assert "Invalid API key" in body["message"]


def test_reviewer_can_access_allowed_endpoint(secured_app):
    """Reviewer token can access review queue with 200."""
    status_code, body = secured_app.handle_request(
        "GET",
        "/api/v1/review/queue",
        headers={"Authorization": "Bearer test-reviewer-key"},
    )
    assert status_code == 200
    assert body["status"] == "success"


def test_viewer_forbidden_from_processing_documents(secured_app):
    """Viewer role must return 403 Forbidden when calling document processing."""
    doc_body = {
        "packet_id": "pkt_001",
        "document_id": "doc_sec_01",
        "document_type": "invoice",
        "extracted_fields": {"subtotal_amount": "100.00", "tax_amount": "18.00", "total_amount": "118.00"},
        "tenant_id": "tenant_default",
    }
    status_code, body = secured_app.handle_request(
        "POST",
        "/api/v1/documents/process",
        body=doc_body,
        headers={"X-API-Key": "test-viewer-key"},
    )
    assert status_code == 403
    assert body["status"] == "error"
    assert "Role 'viewer' does not have required permissions" in body["message"]


def test_viewer_allowed_to_query_rag(secured_app):
    """Viewer role has read permissions and can query RAG."""
    status_code, body = secured_app.handle_request(
        "POST",
        "/api/v1/rag/query",
        body={"query": "What is the invoice total?"},
        headers={"X-API-Key": "test-viewer-key"},
    )
    assert status_code == 200
    assert body["status"] == "success"


def test_cross_tenant_access_denied_with_403(secured_app):
    """Reviewer assigned to 'tenant_default' cannot access documents for 'tenant_restricted'."""
    doc_body = {
        "packet_id": "pkt_other",
        "document_id": "doc_other_01",
        "document_type": "invoice",
        "extracted_fields": {"total_amount": "100.00"},
        "tenant_id": "tenant_restricted",
    }
    status_code, body = secured_app.handle_request(
        "POST",
        "/api/v1/documents/process",
        body=doc_body,
        headers={"Authorization": "Bearer test-reviewer-key"},
    )
    assert status_code == 403
    assert body["status"] == "error"
    assert "Cross-tenant access denied" in body["message"]


def test_admin_wildcard_accesses_any_tenant(secured_app):
    """Admin role with '*' tenant can access documents in any tenant."""
    doc_body = {
        "packet_id": "pkt_other",
        "document_id": "doc_other_02",
        "document_type": "invoice",
        "extracted_fields": {
            "invoice_number": "INV-ADMIN-1",
            "subtotal_amount": "100.00",
            "tax_amount": "18.00",
            "total_amount": "118.00",
        },
        "tenant_id": "tenant_restricted",
    }
    status_code, body = secured_app.handle_request(
        "POST",
        "/api/v1/documents/process",
        body=doc_body,
        headers={"Authorization": "Bearer test-admin-key"},
    )
    assert status_code == 200
    assert body["status"] == "success"


# =========================================================================
# File Upload Endpoint & Multipart Stream Tests (Sprint 4)
# =========================================================================

def test_document_upload_multipart_form_data(api_app):
    """Verifies multipart/form-data document upload and end-to-end pipeline processing."""
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (120, 80), (255, 255, 255)).save(buf, format="JPEG")
    file_bytes = buf.getvalue()

    boundary = "----TestBoundaryDocuForge99"
    delimiter = f"--{boundary}\r\n".encode("utf-8")
    closing = f"--{boundary}--\r\n".encode("utf-8")

    part_packet = (
        delimiter +
        b'Content-Disposition: form-data; name="packet_id"\r\n\r\n' +
        b'pkt_upload_001\r\n'
    )
    part_type = (
        delimiter +
        b'Content-Disposition: form-data; name="document_type"\r\n\r\n' +
        b'invoice\r\n'
    )
    part_file = (
        delimiter +
        b'Content-Disposition: form-data; name="file"; filename="sample_invoice.jpg"\r\n' +
        b'Content-Type: image/jpeg\r\n\r\n' +
        file_bytes + b'\r\n'
    )
    multipart_body = part_packet + part_type + part_file + closing

    status_code, body = api_app.handle_request(
        method="POST",
        path="/api/v1/documents/upload",
        body=multipart_body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )

    assert status_code == 200
    assert body["status"] == "success"
    assert body["packet_id"] == "pkt_upload_001"
    assert "document_id" in body
    assert "decision" in body
    assert "extracted_fields" in body


def test_document_upload_via_json_file_path(api_app):
    """Verifies file path upload via JSON payload."""
    status_code, body = api_app.handle_request(
        method="POST",
        path="/api/v1/documents/upload",
        body={
            "file_path": "data/samples/airtel_caf_sample.jpg",
            "document_type": "invoice",
            "packet_id": "pkt_json_002",
        },
        headers={"Content-Type": "application/json"},
    )
    assert status_code == 200
    assert body["status"] == "success"
    assert body["packet_id"] == "pkt_json_002"


def test_document_upload_unsupported_extension_returns_400(api_app):
    """Verifies that uploading a disallowed file extension returns 400 Bad Request."""
    boundary = "----TestBoundaryInvalid"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="malicious_payload.exe"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
        f"MZ binary content\r\n"
        f"--{boundary}--\r\n"
    ).encode("utf-8")

    status_code, body = api_app.handle_request(
        method="POST",
        path="/api/v1/documents/upload",
        body=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert status_code == 400
    assert body["status"] == "error"
    assert "Unsupported file extension" in body["message"]


def test_document_upload_missing_file_part_returns_400(api_app):
    """Verifies that a multipart upload missing the 'file' field returns 400."""
    boundary = "----TestBoundaryNoFile"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="packet_id"\r\n\r\n'
        f"pkt_missing\r\n"
        f"--{boundary}--\r\n"
    ).encode("utf-8")

    status_code, body = api_app.handle_request(
        method="POST",
        path="/api/v1/documents/upload",
        body=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert status_code == 400
    assert body["status"] == "error"
    assert "Missing required 'file' part" in body["message"]


def test_document_upload_auth_enforcement(secured_app):
    """Verifies that the upload endpoint enforces RBAC permissions."""
    # 1. Unauthenticated -> 401
    code_unauth, _ = secured_app.handle_request(
        "POST",
        "/api/v1/documents/upload",
        body={"file_path": "data/samples/airtel_caf_sample.jpg"},
    )
    assert code_unauth == 401

    # 2. Viewer role -> 403 Forbidden
    code_viewer, body_viewer = secured_app.handle_request(
        "POST",
        "/api/v1/documents/upload",
        body={"file_path": "data/samples/airtel_caf_sample.jpg"},
        headers={"X-API-Key": "test-viewer-key"},
    )
    assert code_viewer == 403
    assert "Role 'viewer' does not have required permissions" in body_viewer["message"]

    # 3. Reviewer role -> 200 OK
    code_reviewer, body_reviewer = secured_app.handle_request(
        "POST",
        "/api/v1/documents/upload",
        body={"file_path": "data/samples/airtel_caf_sample.jpg"},
        headers={"Authorization": "Bearer test-reviewer-key"},
    )
    assert code_reviewer == 200
    assert body_reviewer["status"] == "success"


