"""
Universal AI Document Intelligence Platform — Authentication & RBAC Engine
Sprint 1 Implementation:
  - Role-Based Access Control (RBAC): ADMIN, REVIEWER, VIEWER
  - API Key and Bearer token verification
  - Multi-tenant data isolation and tenancy boundary enforcement
  - Configurable authentication toggle (DOCUFORGE_AUTH_ENABLED)
"""

import json
import os
from enum import Enum
from typing import Dict, Any, List, Optional, Tuple, Set
from pydantic import BaseModel, Field


class Role(str, Enum):
    ADMIN = "admin"
    REVIEWER = "reviewer"
    VIEWER = "viewer"


class AuthenticatedUser(BaseModel):
    user_id: str
    role: Role
    tenant_id: str = "*"  # "*" permits all tenants (super-admin/platform-wide)
    description: Optional[str] = None


def _load_keys_from_env() -> Dict[str, AuthenticatedUser]:
    """Loads API keys exclusively from environment variables (fail-closed when unset)."""
    keys: Dict[str, AuthenticatedUser] = {}
    raw_json = os.environ.get("DOCUFORGE_API_KEYS", "").strip()
    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                for api_key, meta in parsed.items():
                    if not isinstance(api_key, str) or not api_key.strip():
                        continue
                    if isinstance(meta, dict):
                        role_str = str(meta.get("role", Role.VIEWER.value)).lower()
                        role = Role(role_str) if role_str in {r.value for r in Role} else Role.VIEWER
                        keys[api_key.strip()] = AuthenticatedUser(
                            user_id=str(meta.get("user_id", f"usr_{role.value}")),
                            role=role,
                            tenant_id=str(meta.get("tenant_id", "*")),
                            description=meta.get("description"),
                        )
        except Exception:
            # Fail closed on malformed JSON configuration
            return {}

    single_key = os.environ.get("DOCUFORGE_API_KEY", "").strip()
    if single_key:
        keys[single_key] = AuthenticatedUser(
            user_id="usr_env_admin",
            role=Role.ADMIN,
            tenant_id="*",
            description="Environment Admin Key",
        )
    return keys


class AuthManager:
    """
    Manages API keys, tokens, role authorization, and tenant isolation.
    """

    def __init__(self, auth_enabled: Optional[bool] = None):
        if auth_enabled is None:
            env_val = os.environ.get("DOCUFORGE_AUTH_ENABLED", "true").lower()
            self.auth_enabled = env_val not in ("false", "0", "no", "off")
        else:
            self.auth_enabled = auth_enabled

        self._keys: Dict[str, AuthenticatedUser] = _load_keys_from_env()

    def register_key(
        self,
        api_key: str,
        user_id: str,
        role: Role,
        tenant_id: str = "*",
        description: Optional[str] = None,
    ) -> None:
        """Registers a new API key or Bearer token."""
        self._keys[api_key] = AuthenticatedUser(
            user_id=user_id,
            role=role,
            tenant_id=tenant_id,
            description=description,
        )

    def extract_token(self, headers: Optional[Dict[str, str]]) -> Optional[str]:
        """Extracts Bearer token or X-API-Key from HTTP headers (case-insensitive)."""
        if not headers:
            return None

        norm_headers = {str(k).lower(): str(v) for k, v in headers.items()}

        # 1. Check Authorization: Bearer <token>
        auth_val = norm_headers.get("authorization")
        if auth_val:
            parts = auth_val.strip().split()
            if len(parts) == 2 and parts[0].lower() == "bearer":
                return parts[1]
            return auth_val.strip()

        # 2. Check X-API-Key / API-Key
        if "x-api-key" in norm_headers:
            return norm_headers["x-api-key"].strip()
        if "api-key" in norm_headers:
            return norm_headers["api-key"].strip()

        return None

    def authenticate(self, headers: Optional[Dict[str, str]]) -> Tuple[Optional[AuthenticatedUser], Optional[str]]:
        """
        Validates token from request headers.
        Returns (user, error_message).
        If auth is disabled, returns an ADMIN user with wildcard tenant access.
        """
        if not self.auth_enabled:
            return AuthenticatedUser(
                user_id="anonymous_dev",
                role=Role.ADMIN,
                tenant_id="*",
                description="Development Bypass User",
            ), None

        if not self._keys:
            return None, "Authentication is enabled, but no API keys are configured."

        token = self.extract_token(headers)
        if not token:
            return None, "Missing authentication credentials. Provide 'Authorization: Bearer <token>' or 'X-API-Key'."

        user = self._keys.get(token)
        if not user:
            return None, "Invalid API key or Bearer token."

        return user, None

    def authorize(
        self,
        user: AuthenticatedUser,
        allowed_roles: Set[Role],
        target_tenant_id: Optional[str] = None,
    ) -> Tuple[bool, Optional[str]]:
        """
        Verifies role permission and tenant boundary isolation.
        Returns (is_authorized, rejection_reason).
        """
        # Role check
        if user.role not in allowed_roles:
            role_names = [r.value for r in allowed_roles]
            return False, f"Forbidden: Role '{user.role.value}' does not have required permissions ({role_names})."

        # Multi-tenant boundary check
        if target_tenant_id and user.tenant_id != "*":
            if user.tenant_id != target_tenant_id:
                return False, f"Forbidden: Cross-tenant access denied. User belongs to '{user.tenant_id}', target is '{target_tenant_id}'."

        return True, None
