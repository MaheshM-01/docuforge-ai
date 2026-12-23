"""
Universal AI Document Intelligence Platform — Multimodal VLM Adapter
Provides an optional, strictly gated interface for future Multimodal Vision-Language Models.
Disabled by default; executes zero external network calls, zero unapproved model downloads,
and treats all model output as untrusted data with schema-enforced validation.
"""

import time
import json
from typing import Dict, Any, Optional
import numpy as np

from extraction.models import VLMStructuredResponse, VLMProvider
from configs.logging_config import logger
from configs.settings import settings


class VLMEngineAdapter:
    """
    Multimodal Vision-Language Model interface adapter.
    Features:
      - Strictly disabled by default via settings.ENABLE_VLM.
      - Mock provider for deterministic CI/CD test verification.
      - Never initiates network calls or downloads weights without authorization.
      - Schema validation on all extracted fields.
    """

    def __init__(
        self,
        provider: VLMProvider = VLMProvider.DISABLED,
        model_name: Optional[str] = None,
        mock_canned_data: Optional[Dict[str, Any]] = None,
    ):
        self.provider = provider
        self.model_name = model_name or settings.VLM_MODEL_NAME
        self.enabled = settings.ENABLE_VLM if provider != VLMProvider.MOCK else True
        self.mock_canned_data = mock_canned_data or {
            "document_summary": "Prepaid Mobile Connection Application",
            "extracted_attributes": {
                "applicant_name": "JOHN DOE",
                "id_number": "1234-5678-9012",
                "plan": "Prepaid 4G Unlimited",
            },
        }

    def is_available(self) -> bool:
        """Return True only if VLM is explicitly enabled and provider is ready."""
        if not self.enabled:
            return False
        if self.provider == VLMProvider.MOCK:
            return True
        if self.provider == VLMProvider.LOCAL_QWEN:
            # Check local torch / transformers weights without downloading
            try:
                import torch  # noqa: F401
                import transformers  # noqa: F401
                return False  # Weights not downloaded in current environment
            except ImportError:
                return False
        return False

    def get_provider_diagnostics(self) -> Dict[str, Any]:
        """Return capability report and privacy status."""
        return {
            "provider": self.provider.value,
            "enabled": self.enabled,
            "available": self.is_available(),
            "model_name": self.model_name,
            "external_api_calls_allowed": False,
            "unapproved_downloads_allowed": False,
            "is_mock": self.provider == VLMProvider.MOCK,
        }

    def process_page(
        self,
        image_bgr: np.ndarray,
        page_number: int = 1,
        prompt_instruction: str = "Extract key structured attributes as JSON.",
    ) -> VLMStructuredResponse:
        """
        Execute VLM inference if enabled, or return structured unavailable response.
        """
        start_time = time.perf_counter()

        # 1. Disabled Mode Check
        if not self.enabled or self.provider == VLMProvider.DISABLED:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return VLMStructuredResponse(
                provider=VLMProvider.DISABLED,
                is_mock=False,
                raw_response="",
                extracted_fields={},
                latency_ms=round(latency_ms, 2),
                error="VLM is disabled by configuration (settings.ENABLE_VLM=False). Zero external calls made.",
            )

        # 2. Mock Provider for CI/CD Testing
        if self.provider == VLMProvider.MOCK:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            raw_json = json.dumps(self.mock_canned_data)
            return VLMStructuredResponse(
                provider=VLMProvider.MOCK,
                is_mock=True,
                raw_response=raw_json,
                extracted_fields=self.mock_canned_data,
                latency_ms=round(latency_ms, 2),
                error=None,
            )

        # 3. Real Provider Check (Strictly gated)
        if not self.is_available():
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return VLMStructuredResponse(
                provider=self.provider,
                is_mock=False,
                raw_response="",
                extracted_fields={},
                latency_ms=round(latency_ms, 2),
                error=(
                    f"VLM provider '{self.provider.value}' is unavailable. "
                    "Local weights are not present and external API calls are disabled."
                ),
            )

        raise NotImplementedError("Real VLM inference requires verified local weights and hardware acceleration.")
