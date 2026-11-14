"""
DocuForge Enterprise Telecom KYC - Resilient Base API Client
Features exponential backoff with full jitter, connection pooling,
idempotency key generation, sensitive data redaction, and bounded retries.
"""

from abc import ABC
import logging
import random
import re
import time
from typing import Any, Dict, Optional, Set
import requests

from enterprise_kyc_extractor.integrations.circuit_breaker import CircuitBreaker

logger = logging.getLogger("DocuForge.Integrations.BaseClient")


def redact_sensitive_payload(data: Any) -> Any:
    """
    Recursively redacts sensitive PII (Aadhaar, auth tokens, passwords)
    before writing to logs or error diagnostics.
    """
    if isinstance(data, dict):
        redacted = {}
        for k, v in data.items():
            if any(term in k.lower() for term in ["auth", "token", "secret", "password", "key", "api_key"]):
                redacted[k] = "[REDACTED_SECRET]"
            elif "aadhaar" in k.lower() and isinstance(v, str):
                # Mask first 8 digits of Aadhaar (UIDAI compliance)
                clean_aadhaar = re.sub(r"\D", "", v)
                if len(clean_aadhaar) == 12:
                    redacted[k] = f"XXXX-XXXX-{clean_aadhaar[-4:]}"
                else:
                    redacted[k] = "[REDACTED_AADHAAR]"
            else:
                redacted[k] = redact_sensitive_payload(v)
        return redacted
    elif isinstance(data, list):
        return [redact_sensitive_payload(item) for item in data]
    elif isinstance(data, str):
        # Mask inline 12-digit numbers resembling Aadhaar
        return re.sub(r"\b\d{4}\s?\d{4}\s?(\d{4})\b", r"XXXX-XXXX-\1", data)
    return data


class BaseAPIClient(ABC):
    """
    Industrial-grade HTTP client with fault-tolerance and regulatory compliance.
    """

    RETRYABLE_STATUS_CODES: Set[int] = {429, 500, 502, 503, 504}
    NON_RETRYABLE_STATUS_CODES: Set[int] = {400, 401, 403, 404, 422}

    def __init__(
        self,
        service_name: str,
        base_url: str,
        api_key: Optional[str] = None,
        connect_timeout: float = 3.0,
        read_timeout: float = 6.0,
        max_retries: int = 3,
        backoff_base_sec: float = 0.5,
        backoff_max_sec: float = 5.0,
        circuit_breaker: Optional[CircuitBreaker] = None,
    ):
        self.service_name = service_name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = (connect_timeout, read_timeout)
        self.max_retries = max_retries
        self.backoff_base = backoff_base_sec
        self.backoff_max = backoff_max_sec
        self.circuit_breaker = circuit_breaker or CircuitBreaker(service_name=service_name)

        # Standardized requests session with keep-alive connection pooling
        self.session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=15,
            pool_maxsize=30,
            max_retries=0  # Handled programmatically for full jitter control
        )
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    def _get_headers(self, idempotency_key: Optional[str] = None) -> Dict[str, str]:
        """Constructs standardized HTTP headers."""
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": f"DocuForge-TelecomKYC-Appliance/2.0 ({self.service_name})",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
            headers["X-API-Key"] = self.api_key
        if idempotency_key:
            headers["X-Idempotency-Key"] = idempotency_key
        return headers

    def _compute_backoff(self, attempt: int, response: Optional[requests.Response] = None) -> float:
        """
        Calculates exponential backoff delay with full jitter.
        Honors upstream 'Retry-After' header if present on HTTP 429.
        """
        if response is not None and response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            if retry_after and retry_after.isdigit():
                return float(retry_after)

        exp_delay = min(self.backoff_max, self.backoff_base * (2 ** attempt))
        return random.uniform(0, exp_delay)

    def request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        idempotency_key: Optional[str] = None,
        fallback: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Executes outbound HTTP request protected by Circuit Breaker and Exponential Backoff.
        """
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        headers = self._get_headers(idempotency_key)

        def _do_request() -> Dict[str, Any]:
            last_exception: Optional[Exception] = None

            for attempt in range(self.max_retries + 1):
                try:
                    start_time = time.perf_counter()
                    logger.debug(
                        f"[{self.service_name}] Outbound {method} {url} (Attempt {attempt + 1}/{self.max_retries + 1}) | "
                        f"Payload: {redact_sensitive_payload(json_data)}"
                    )

                    response = self.session.request(
                        method=method.upper(),
                        url=url,
                        params=params,
                        json=json_data,
                        headers=headers,
                        timeout=self.timeout
                    )
                    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

                    # 1. Successful response
                    if response.status_code in (200, 201, 202):
                        logger.info(f"[{self.service_name}] Success ({response.status_code}) in {elapsed_ms:.1f}ms")
                        return response.json() if response.content else {}

                    # 2. Non-retryable client error (Fail fast)
                    if response.status_code in self.NON_RETRYABLE_STATUS_CODES:
                        err_msg = (
                            f"[{self.service_name}] Non-retryable error ({response.status_code}): "
                            f"{redact_sensitive_payload(response.text)}"
                        )
                        logger.error(err_msg)
                        response.raise_for_status()

                    # 3. Retryable server error or rate-limit
                    if response.status_code in self.RETRYABLE_STATUS_CODES:
                        if attempt < self.max_retries:
                            backoff = self._compute_backoff(attempt, response)
                            logger.warning(
                                f"[{self.service_name}] Retryable status {response.status_code}. "
                                f"Backing off for {backoff:.2f}s..."
                            )
                            time.sleep(backoff)
                            continue
                        else:
                            response.raise_for_status()

                except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                    last_exception = exc
                    if attempt < self.max_retries:
                        backoff = self._compute_backoff(attempt)
                        logger.warning(f"[{self.service_name}] Network {type(exc).__name__}. Retrying in {backoff:.2f}s...")
                        time.sleep(backoff)
                    else:
                        raise

            if last_exception:
                raise last_exception
            raise RuntimeError(f"[{self.service_name}] Exhausted {self.max_retries} retries without resolution.")

        # Delegate execution through Circuit Breaker
        return self.circuit_breaker.execute(_do_request, fallback=fallback)
