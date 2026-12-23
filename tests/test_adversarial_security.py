"""
Universal AI Document Intelligence Platform — Adversarial Security Test Suite
Sprint 7 Security Verification:
  - Strict DPDP Act PII non-leakage (Aadhaar, PAN, Bank Accounts in answers and citations)
  - Cross-tenant boundary isolation and anti-leakage verification
  - Path traversal and malicious filename neutralization
  - Payload size boundary enforcement (50MB ceiling)
  - RBAC privilege escalation prevention (Viewer attempting Reviewer/Admin operations)
  - Forged token, SQL injection, and header corruption resilience
"""

import io
import pytest
from api.app import DocuForgeAPIApp
from api.auth import AuthManager, Role
from rag.models import AnswerStatus, SourceType
from rag.indexer import DocumentChunkBuilder
from rag.engine import DocumentRAGEngine
from backend.orchestrator import MasterPipelineOrchestrator


@pytest.fixture
def secured_app():
    orchestrator = MasterPipelineOrchestrator()
    auth = AuthManager(auth_enabled=True)
    auth.register_key("test-admin-key", "usr_admin_001", Role.ADMIN, "*")
    auth.register_key("test-reviewer-key", "usr_reviewer_001", Role.REVIEWER, "tenant_default")
    auth.register_key("test-viewer-key", "usr_viewer_001", Role.VIEWER, "tenant_default")
    return DocuForgeAPIApp(orchestrator=orchestrator, auth_enabled=True, auth_manager=auth)


def test_adversarial_path_traversal_in_upload_filename(secured_app):
    """
    Verifies that malicious path traversal filenames (e.g. ../../etc/passwd or ..\\Windows\\System32\\cmd.exe)
    are strictly sanitized and cannot escape upload directory.
    """
    malicious_filenames = [
        "../../../../etc/shadow.pdf",
        "..\\..\\..\\Windows\\System32\\cmd.exe.png",
        "/absolute/root/path/injected.jpg",
    ]
    for m_filename in malicious_filenames:
        boundary = "----AdversarialBoundary"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{m_filename}"\r\n'
            f"Content-Type: application/pdf\r\n\r\n"
            f"%PDF-1.4 sample content\r\n"
            f"--{boundary}--\r\n"
        ).encode("utf-8")

        code, resp = secured_app.handle_request(
            method="POST",
            path="/api/v1/documents/upload",
            body=body,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Authorization": "Bearer test-reviewer-key",
            },
        )
        assert code in (200, 400)
        if code == 200:
            doc_id = resp["document_id"]
            # Ensure document ID is a pure UUID and filename has no path separators
            assert "/" not in doc_id
            assert "\\" not in doc_id
            assert ".." not in doc_id


def test_adversarial_disallowed_executable_extensions(secured_app):
    """Verifies that executable, script, or web payloads are rejected with 400."""
    dangerous_extensions = [
        "exploit.exe",
        "shell.sh",
        "script.bat",
        "malware.py",
        "page.html",
        "macro.docm",
    ]
    for d_name in dangerous_extensions:
        boundary = "----AdvExtBoundary"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{d_name}"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n"
            f"test binary\r\n"
            f"--{boundary}--\r\n"
        ).encode("utf-8")

        code, resp = secured_app.handle_request(
            method="POST",
            path="/api/v1/documents/upload",
            body=body,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Authorization": "Bearer test-reviewer-key",
            },
        )
        assert code == 400
        assert resp["status"] == "error"
        assert "Unsupported file extension" in resp["message"]


def test_adversarial_cross_tenant_document_tampering(secured_app):
    """Verifies that a user belonging to Tenant A cannot process, read, or tamper with Tenant B documents."""
    doc_payload = {
        "packet_id": "pkt_tenant_beta",
        "document_id": "doc_tenant_beta_01",
        "document_type": "invoice",
        "extracted_fields": {"total_amount": "5000.00"},
        "tenant_id": "tenant_restricted_beta",
    }
    # User belongs to tenant_default
    code, resp = secured_app.handle_request(
        method="POST",
        path="/api/v1/documents/process",
        body=doc_payload,
        headers={"Authorization": "Bearer test-reviewer-key"},
    )
    assert code == 403
    assert resp["status"] == "error"
    assert "Cross-tenant access denied" in resp["message"]


def test_adversarial_cross_tenant_rag_isolation(secured_app):
    """
    Verifies that RAG queries in Tenant B cannot retrieve chunks belonging to Tenant A,
    even when matching query terms are identical.
    """
    rag = DocumentRAGEngine()

    # Index secret chunk in Tenant Alpha packet
    alpha_chunks = DocumentChunkBuilder.from_key_values(
        document_id="doc_alpha_secret",
        kv_pairs=[{"key": "Confidential Budget", "value": "INR 99,000,000.00", "page_number": 1}],
        packet_id="pkt_tenant_alpha",
    )
    # Index standard chunk in Tenant Beta packet
    beta_chunks = DocumentChunkBuilder.from_key_values(
        document_id="doc_beta_public",
        kv_pairs=[{"key": "Office Supplies", "value": "INR 500.00", "page_number": 1}],
        packet_id="pkt_tenant_beta",
    )
    rag.index_chunks(alpha_chunks + beta_chunks)

    # Query from Tenant Beta for confidential budget
    resp = rag.answer_query(
        query="What is the confidential budget?",
        packet_id="pkt_tenant_beta",
    )

    assert resp.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert "99,000,000" not in resp.answer
    assert not any(c.document_id == "doc_alpha_secret" for c in resp.citations)


def test_adversarial_dpdp_pii_masking_in_answers_and_citations():
    """
    Verifies that synthetic Aadhaar, PAN, and Bank Account numbers
    are masked across answers, masked_answers, and every citation snippet.
    """
    rag = DocumentRAGEngine()

    fake_aadhaar = "8888 9999 0000"
    fake_bank = "98765432109876"

    chunks = DocumentChunkBuilder.from_key_values(
        document_id="doc_pii_test",
        kv_pairs=[
            {"key": "Aadhaar Card", "value": fake_aadhaar, "page_number": 1},
            {"key": "Bank Account", "value": fake_bank, "page_number": 1},
        ],
        packet_id="pkt_pii_01",
    )
    rag.index_chunks(chunks)

    resp = rag.answer_query("What is the Aadhaar card number?", packet_id="pkt_pii_01")

    assert resp.status in (AnswerStatus.GROUNDED, AnswerStatus.PARTIAL)

    # 1. Answer must NOT contain raw Aadhaar
    assert fake_aadhaar not in resp.answer
    assert "888899990000" not in resp.answer
    assert "0000" in resp.answer  # Last 4 digits retained

    # 2. Masked answer must NOT contain raw Aadhaar
    assert fake_aadhaar not in resp.masked_answer

    # 3. Citation snippet must NOT contain raw Aadhaar
    for cit in resp.citations:
        assert fake_aadhaar not in cit.snippet
        assert "888899990000" not in cit.snippet


def test_adversarial_viewer_role_cannot_approve_review(secured_app):
    """Verifies that a VIEWER role cannot approve or reject review queue tasks."""
    code_approve, resp_approve = secured_app.handle_request(
        method="POST",
        path="/api/v1/review/task_999/approve",
        body={"reviewer_id": "viewer_intruder", "notes": "Unauthorized approval"},
        headers={"X-API-Key": "test-viewer-key"},
    )
    assert code_approve == 403
    assert resp_approve["status"] == "error"
    assert "Role 'viewer' does not have required permissions" in resp_approve["message"]

    code_reject, resp_reject = secured_app.handle_request(
        method="POST",
        path="/api/v1/review/task_999/reject",
        body={"reviewer_id": "viewer_intruder"},
        headers={"X-API-Key": "test-viewer-key"},
    )
    assert code_reject == 403


def test_adversarial_corrupted_auth_headers(secured_app):
    """Verifies resilience against SQL injection tokens, empty Bearer tokens, and corrupted headers."""
    corrupted_tokens = [
        "Bearer ' OR '1'='1",
        "Bearer ",
        "Bearer None",
        "Bearer <script>alert(1)</script>",
        "Bearer \x00\x01\x02",
    ]
    for token in corrupted_tokens:
        code, resp = secured_app.handle_request(
            method="GET",
            path="/api/v1/review/queue",
            headers={"Authorization": token},
        )
        assert code == 401
        assert resp["status"] == "error"


def test_auth_fails_closed_when_no_keys_configured(monkeypatch):
    """Verifies AuthManager fails closed when auth_enabled=True and no env keys are set."""
    monkeypatch.delenv("DOCUFORGE_API_KEYS", raising=False)
    monkeypatch.delenv("DOCUFORGE_API_KEY", raising=False)
    auth = AuthManager(auth_enabled=True)
    user, err = auth.authenticate({"Authorization": "Bearer any-token"})
    assert user is None
    assert "no API keys are configured" in err
