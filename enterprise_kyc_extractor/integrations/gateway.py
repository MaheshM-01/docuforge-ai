"""
DocuForge Enterprise Telecom KYC - Unified Integrations Gateway
Facade coordinating UIDAI e-KYC, DoT TAFCOP multi-SIM check,
India Post PIN verification, and Core Telecom BSS SIM activation.
"""

from datetime import datetime, timezone
import logging
from typing import Any, Dict, Optional

from enterprise_kyc_extractor.integrations.uidai_client import UIDAIClient
from enterprise_kyc_extractor.integrations.dot_client import DoTClient
from enterprise_kyc_extractor.integrations.indiapost_client import IndiaPostClient
from enterprise_kyc_extractor.integrations.telecom_bss_client import TelecomBSSClient
from enterprise_kyc_extractor.models.schemas import AirtelCAFRecord

logger = logging.getLogger("DocuForge.Integrations.Gateway")


class TelecomVerificationGateway:
    """
    Enterprise facade coordinating external verification pipelines.
    """

    def __init__(
        self,
        uidai_client: Optional[UIDAIClient] = None,
        dot_client: Optional[DoTClient] = None,
        indiapost_client: Optional[IndiaPostClient] = None,
        bss_client: Optional[TelecomBSSClient] = None,
    ):
        self.uidai = uidai_client or UIDAIClient()
        self.dot = dot_client or DoTClient()
        self.indiapost = indiapost_client or IndiaPostClient()
        self.bss = bss_client or TelecomBSSClient()

    def verify_kyc_compliance(self, record: AirtelCAFRecord) -> Dict[str, Any]:
        """
        Runs comprehensive multi-authority KYC compliance checks:
        1. UIDAI Aadhaar identity verification
        2. DoT TAFCOP multi-SIM fraud risk check
        3. India Post PIN code jurisdiction validation
        """
        logger.info(f"Initiating multi-authority compliance check for CAF: {record.identifiers.serial_barcode}")

        # 1. UIDAI Check
        uidai_res = self.uidai.verify_demographic_identity(
            aadhaar_number=record.identifiers.aadhaar_number,
            full_name=record.subscriber.full_name,
            dob=record.subscriber.dob,
            gender=record.subscriber.gender.value if hasattr(record.subscriber.gender, "value") else str(record.subscriber.gender),
            pin_code=record.address.pin_code,
            idempotency_key=f"UIDAI-{record.identifiers.serial_barcode}",
        )

        # 2. DoT Multi-SIM Limit Check
        dot_res = self.dot.check_subscriber_sim_count(
            aadhaar_number=record.identifiers.aadhaar_number,
            allocated_mobile_number=record.identifiers.allocated_mobile_number,
            idempotency_key=f"DOT-{record.identifiers.serial_barcode}",
        )

        # 3. India Post PIN Check
        postal_res = self.indiapost.validate_pincode(record.address.pin_code)

        # Compute composite compliance verdict
        is_compliant = (
            uidai_res.get("auth_status") == "MATCH"
            and not dot_res.get("exceeds_dot_limit", False)
            and postal_res.get("is_valid", False)
        )

        return {
            "serial_barcode": record.identifiers.serial_barcode,
            "overall_compliance": "PASSED" if is_compliant else "FLAGGED_FOR_AUDIT",
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "uidai_auth": uidai_res,
            "dot_tafcop": dot_res,
            "india_post": postal_res,
            "can_auto_activate": is_compliant and (record.decision.value if hasattr(record.decision, "value") else str(record.decision)) == "AUTO_APPROVED",
        }

    def submit_sim_activation(self, record: AirtelCAFRecord) -> Dict[str, Any]:
        """
        Submits verified CAF to Telecom BSS/OSS HLR provisioning engine.
        """
        decision_val = record.decision.value if hasattr(record.decision, "value") else str(record.decision)
        if decision_val != "AUTO_APPROVED":
            return {
                "provisioning_status": "REJECTED_KYC_INCOMPLETE",
                "message": f"Cannot activate SIM: Record decision is '{decision_val}'. Only AUTO_APPROVED records can be provisioned.",
                "serial_barcode": record.identifiers.serial_barcode,
            }

        kyc_token = f"DOCUFORGE-VERIFIED-{record.identifiers.serial_barcode}-{record.identifiers.aadhaar_number[-4:]}"
        return self.bss.activate_sim_card(
            serial_barcode=record.identifiers.serial_barcode,
            allocated_mobile_number=record.identifiers.allocated_mobile_number,
            sim_iccid=record.identifiers.sim_iccid,
            subscriber_name=record.subscriber.full_name,
            kyc_audit_token=kyc_token,
        )

    def get_health_status(self) -> Dict[str, Any]:
        """
        Returns circuit breaker telemetry and connectivity state for all upstream gateways.
        """
        return {
            "status": "operational",
            "gateways": {
                "uidai": self.uidai.circuit_breaker.get_metrics(),
                "dot_tafcop": self.dot.circuit_breaker.get_metrics(),
                "india_post": self.indiapost.circuit_breaker.get_metrics(),
                "telecom_bss": self.bss.circuit_breaker.get_metrics(),
            },
        }
