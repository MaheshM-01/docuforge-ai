"""
DocuForge Enterprise Telecom KYC - Circuit Breaker Pattern
Protects external upstream gateways (UIDAI, DoT, India Post, Telecom BSS)
from cascading failures and prevents resource exhaustion during outages.
"""

from datetime import datetime, timezone
from enum import Enum
import logging
import threading
import time
from typing import Callable, Optional, Type, Tuple, Any

logger = logging.getLogger("DocuForge.Integrations.CircuitBreaker")


class CircuitState(str, Enum):
    CLOSED = "CLOSED"          # Normal operation: requests pass through
    OPEN = "OPEN"              # Service degraded: fast-fail without calling external gateway
    HALF_OPEN = "HALF_OPEN"    # Probing: allowing canary test request to verify upstream recovery


class CircuitBreakerOpenException(Exception):
    """Raised when an operation is attempted while the circuit breaker is OPEN."""
    def __init__(self, service_name: str, cooldown_remaining: float):
        self.service_name = service_name
        self.cooldown_remaining = round(cooldown_remaining, 2)
        super().__init__(
            f"Circuit breaker for upstream service '{service_name}' is OPEN. "
            f"Failing fast. Retry in {self.cooldown_remaining}s."
        )


class CircuitBreaker:
    """
    Thread-safe state machine implementing the canonical Circuit Breaker design pattern.
    """

    def __init__(
        self,
        service_name: str,
        failure_threshold: int = 3,
        recovery_timeout: float = 30.0,
        expected_exceptions: Tuple[Type[Exception], ...] = (Exception,),
    ):
        self.service_name = service_name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exceptions = expected_exceptions

        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._last_state_change = time.time()
        self._last_failure_time: Optional[float] = None
        self._lock = threading.RLock()

    @property
    def state(self) -> CircuitState:
        with self._lock:
            # Check if recovery timeout elapsed while OPEN
            if self._state == CircuitState.OPEN:
                if (time.time() - self._last_state_change) >= self.recovery_timeout:
                    self._transition_to(CircuitState.HALF_OPEN)
            return self._state

    def _transition_to(self, new_state: CircuitState) -> None:
        old_state = self._state
        self._state = new_state
        self._last_state_change = time.time()
        logger.warning(
            f"🚨 Circuit Breaker [{self.service_name}]: Transitioned from {old_state.value} -> {new_state.value}"
        )

    def execute(self, func: Callable[..., Any], *args: Any, fallback: Optional[Callable[..., Any]] = None, **kwargs: Any) -> Any:
        """
        Executes external API call wrapped in circuit state inspection.
        If circuit is OPEN, invokes optional fallback or raises CircuitBreakerOpenException.
        """
        current_state = self.state

        if current_state == CircuitState.OPEN:
            cooldown_left = max(0.0, self.recovery_timeout - (time.time() - self._last_state_change))
            if fallback is not None:
                logger.info(f"Circuit Breaker [{self.service_name}] is OPEN. Executing on-premise fallback.")
                return fallback(*args, **kwargs)
            raise CircuitBreakerOpenException(self.service_name, cooldown_left)

        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except self.expected_exceptions as exc:
            self._on_failure(exc)
            if fallback is not None:
                logger.info(f"Call failed for [{self.service_name}]. Invoking on-premise fallback: {exc}")
                return fallback(*args, **kwargs)
            raise

    def _on_success(self) -> None:
        with self._lock:
            self._success_count += 1
            if self._state == CircuitState.HALF_OPEN:
                logger.info(f"Canary probe succeeded for [{self.service_name}]. Resetting to CLOSED.")
                self._failure_count = 0
                self._transition_to(CircuitState.CLOSED)
            elif self._state == CircuitState.CLOSED:
                self._failure_count = 0

    def _on_failure(self, exc: Exception) -> None:
        with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.time()
            logger.error(
                f"Upstream failure for [{self.service_name}] (Count {self._failure_count}/{self.failure_threshold}): {exc}"
            )

            if self._state in (CircuitState.CLOSED, CircuitState.HALF_OPEN):
                if self._failure_count >= self.failure_threshold:
                    self._transition_to(CircuitState.OPEN)

    def get_metrics(self) -> dict:
        """Returns diagnostic telemetry for health probes and monitoring dashboards."""
        with self._lock:
            cooldown = max(0.0, self.recovery_timeout - (time.time() - self._last_state_change)) if self._state == CircuitState.OPEN else 0.0
            return {
                "service_name": self.service_name,
                "state": self.state.value,
                "failure_count": self._failure_count,
                "failure_threshold": self.failure_threshold,
                "recovery_timeout_sec": self.recovery_timeout,
                "cooldown_remaining_sec": round(cooldown, 2),
                "total_successes": self._success_count,
            }
