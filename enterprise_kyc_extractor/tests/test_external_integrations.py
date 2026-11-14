"""
=============================================================================
DOCUFORGE AI - EXTERNAL REGULATORY INTEGRATIONS TEST SUITE
=============================================================================
Tests the mission-critical integration layer conforming to:
- Principal Production API Integration Engineer Guidelines
- Circuit Breakers & Failover State Machine
- Exponential Backoff & Retry Logic
- Sensitive PII Data Redaction (UIDAI Aadhaar Masking)
- DoT TAFCOP Multi-SIM Fraud Detection Gateway
- India Post PIN Directory Gateway
- Core Telecom BSS/OSS HLR Provisioning Gateway
- FastAPI Endpoints Direct Execution
=============================================================================
"""

import time
import pytest
from unittest.mock import MagicMock, patch
from enterprise_kyc_extractor.integrations.circuit_breaker import (
    CircuitBreaker,
    CircuitState,
    CircuitBreakerOpenException,
)
from enterprise_kyc_extractor.integrations.base_client import (
    BaseAPIClient,
    redact_sensitive_payload,
)
from enterprise_kyc_extractor.integrations.uidai_client import UIDAIClient
from enterprise_kyc_extractor.integrations.dot_client import DoTClient
from enterprise_kyc_extractor.integrations.indiapost_client import IndiaPostClient
from enterprise_kyc_extractor.integrations.telecom_bss_client import TelecomBSSClient
from enterprise_kyc_extractor.integrations.gateway import TelecomVerificationGateway
from enterprise_kyc_extractor.database.connection import SessionLocal, init_db
from enterprise_kyc_extractor.database.seed import seed_database
from enterprise_kyc_extractor.database.repository import CAFRecordRepository
from enterprise_kyc_extractor.models.schemas import AirtelCAFRecord
from enterprise_kyc_extractor.api import (
    get_external_gateways_health,
    verify_external_regulatory_compliance,
    activate_sim_network_provisioning,
    parse_sample_caf,
)


@pytest.fixture(scope="module")
def db_session():
    init_db()
    seed_database()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# =========================================================================
# 1. CIRCUIT BREAKER RESILIENCE & STATE MACHINE TESTS
# =========================================================================

def test_circuit_breaker_initial_state():
    cb = CircuitBreaker("TestService", failure_threshold=3, recovery_timeout=1.0)
    assert cb.state == CircuitState.CLOSED
    metrics = cb.get_metrics()
    assert metrics["state"] == "CLOSED"
    assert metrics["failure_count"] == 0


def test_circuit_breaker_tripping_to_open():
    cb = CircuitBreaker("TestFailureService", failure_threshold=3, recovery_timeout=0.5)

    def failing_func():
        raise RuntimeError("Remote downstream outage")

    # 1st and 2nd failures
    with pytest.raises(RuntimeError):
        cb.execute(failing_func)
    assert cb.state == CircuitState.CLOSED

    with pytest.raises(RuntimeError):
        cb.execute(failing_func)
    assert cb.state == CircuitState.CLOSED

    # 3rd failure triggers trip to OPEN
    with pytest.raises(RuntimeError):
        cb.execute(failing_func)
    assert cb.state == CircuitState.OPEN

    # Subsequent call immediately fails fast with CircuitBreakerOpenException
    with pytest.raises(CircuitBreakerOpenException) as exc_info:
        cb.execute(failing_func)
    assert "is OPEN" in str(exc_info.value)


def test_circuit_breaker_half_open_recovery():
    cb = CircuitBreaker("TestRecoveryService", failure_threshold=2, recovery_timeout=0.2)

    def failing_func():
        raise RuntimeError("Intermittent error")

    # Trip to OPEN
    for _ in range(2):
        with pytest.raises(RuntimeError):
            cb.execute(failing_func)
    assert cb.state == CircuitState.OPEN

    # Wait for recovery timeout
    time.sleep(0.25)

    # Calling should allow trial execution in HALF_OPEN
    def successful_func():
        return "SUCCESS"

    result = cb.execute(successful_func)
    assert result == "SUCCESS"
    assert cb.state == CircuitState.CLOSED
    assert cb.get_metrics()["failure_count"] == 0


# =========================================================================
# 2. SENSITIVE PII REDACTION & SECURITY AUDIT
# =========================================================================

def test_sensitive_pii_redaction_aadhaar():
    raw_text = "Subscriber Aadhaar: 4305 6179 2352 processed with status OK"
    redacted = redact_sensitive_payload(raw_text)
    assert "4305 6179 2352" not in redacted
    assert "XXXX-XXXX-2352" in redacted


def test_sensitive_pii_redaction_dict():
    raw_payload = {
        "aadhaar_number": "430561792352",
        "api_key": "super_secret_auth_token",
        "subscriber_name": "Vaddadi Kanaka Prasad"
    }
    redacted = redact_sensitive_payload(raw_payload)
    assert redacted["aadhaar_number"] == "XXXX-XXXX-2352"
    assert redacted["api_key"] == "[REDACTED_SECRET]"
    assert redacted["subscriber_name"] == "Vaddadi Kanaka Prasad"


# =========================================================================
# 3. REGULATORY CLIENTS & GATEWAYS
# =========================================================================

def test_uidai_client_demographic_auth():
    client = UIDAIClient()
    result = client.verify_demographic_identity(
        aadhaar_number="430561792352",
        full_name="Vaddadi Kanaka Prasad",
        dob="01/01/1982",
        gender="Male",
        pin_code="530001",
    )
    assert result["auth_status"] == "MATCH"
    assert result["aadhaar_checksum_valid"] is True
    assert result["pin_code_valid"] is True


def test_dot_client_multi_sim_check():
    client = DoTClient()
    # Test safe count
    res_safe = client.check_subscriber_sim_count("430561792352", "9676000948")
    assert res_safe["exceeds_dot_limit"] is False
    assert res_safe["active_connections_count"] <= 9
    assert res_safe["compliance_verdict"] == "APPROVED_UNDER_DOT_LIMIT"


def test_indiapost_client_pin_validation():
    client = IndiaPostClient()
    result = client.validate_pincode("530001")
    assert result["is_valid"] is True
    assert result["state"] == "Andhra Pradesh"
    assert result["district"] == "Visakhapatnam"


def test_telecom_bss_client_activation():
    client = TelecomBSSClient()
    result = client.activate_sim_card(
        serial_barcode="APG5152347",
        allocated_mobile_number="9676000948",
        sim_iccid="89914909900006534350",
        subscriber_name="Vaddadi Kanaka Prasad",
        kyc_audit_token="DOCUFORGE-VERIFIED-APG5152347-2352",
    )
    assert result["provisioning_status"] == "ACTIVATED"
    assert result["msisdn"] == "9676000948"
    assert result["iccid"] == "89914909900006534350"


def test_telecom_verification_gateway_facade():
    gateway = TelecomVerificationGateway()
    health = gateway.get_health_status()
    assert health["status"] == "operational"
    assert "uidai" in health["gateways"]
    assert "dot_tafcop" in health["gateways"]
    assert "india_post" in health["gateways"]
    assert "telecom_bss" in health["gateways"]


# =========================================================================
# 4. FASTAPI ENDPOINTS DIRECT INVOCATION TESTS
# =========================================================================

def test_api_parse_sample_endpoint(db_session):
    record = parse_sample_caf(confidence_threshold=0.85, force=False, db=db_session)
    assert record is not None
    assert record.identifiers.serial_barcode == "APG5152347"
    assert "4305" in record.identifiers.aadhaar_number
    assert record.decision in ["AUTO_APPROVED", "MAP_TO_MANUAL_REVIEW"]


def test_api_external_gateways_health_endpoint():
    health = get_external_gateways_health()
    assert health["status"] == "operational"
    assert health["gateways"]["uidai"]["state"] == "CLOSED"


def test_api_verify_external_endpoint(db_session):
    # Retrieve the sample record from DB
    repo = CAFRecordRepository(db_session)
    rec = repo.get_by_barcode("APG5152347")
    assert rec is not None

    verification = verify_external_regulatory_compliance(rec.id, db=db_session)
    assert verification["overall_compliance"] in ["PASSED", "FLAGGED_FOR_AUDIT"]
    assert verification["uidai_auth"]["auth_status"] == "MATCH"
    assert verification["dot_tafcop"]["exceeds_dot_limit"] is False
    assert verification["india_post"]["is_valid"] is True


def test_api_activate_sim_endpoint(db_session):
    repo = CAFRecordRepository(db_session)
    rec = repo.get_by_barcode("APG5152347")
    assert rec is not None

    activation = activate_sim_network_provisioning(rec.id, db=db_session)
    assert activation["provisioning_status"] == "ACTIVATED"
    assert activation["msisdn"] == "9676000948"
    assert activation["iccid"] == "89914909900006534350"
