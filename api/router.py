"""
Universal AI Document Intelligence Platform — REST Router & Request Dispatcher
Phase 11 Implementation & Sprint 1 Hardening:
  - Pattern-based URL routing with path variable extraction (e.g. /review/{task_id}/correct)
  - HTTP method dispatch (GET, POST, PUT, DELETE)
  - Role-Based Access Control (RBAC) & multi-tenant isolation enforcement
  - JSON payload validation and structured error responses
  - In-process dispatch for deterministic, zero-network, sub-millisecond execution
"""

import json
import re
from typing import Callable, Dict, Any, List, Optional, Tuple, NamedTuple, Set
from urllib.parse import urlparse, parse_qs


class RouteMatch(NamedTuple):
    handler: Callable
    path_params: Dict[str, str]
    roles: Optional[Set[Any]] = None


class APIRouter:
    """
    Lightweight REST router with path parameter matching, RBAC enforcement,
    multi-tenant isolation, and error isolation.
    """

    def __init__(self, prefix: str = "", auth_manager: Optional[Any] = None):
        self.prefix = prefix.rstrip("/")
        self.auth_manager = auth_manager
        # List of (method, regex_pattern, param_names, handler, roles)
        self.routes: List[Tuple[str, re.Pattern, List[str], Callable, Optional[Set[Any]]]] = []

    def add_route(
        self,
        method: str,
        path: str,
        handler: Callable,
        roles: Optional[Set[Any]] = None,
    ) -> None:
        """Registers a route pattern with an HTTP method, handler, and optional RBAC roles."""
        full_path = f"{self.prefix}/{path.lstrip('/')}".rstrip("/")
        if not full_path:
            full_path = "/"

        # Convert path variables like {task_id} to regex named captures
        param_names = re.findall(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}", full_path)
        pattern_str = "^" + re.sub(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}", r"([^/]+)", full_path) + "$"
        regex = re.compile(pattern_str)
        self.routes.append((method.upper(), regex, param_names, handler, roles))

    def get(self, path: str, roles: Optional[Set[Any]] = None):
        def decorator(handler: Callable):
            self.add_route("GET", path, handler, roles=roles)
            return handler
        return decorator

    def post(self, path: str, roles: Optional[Set[Any]] = None):
        def decorator(handler: Callable):
            self.add_route("POST", path, handler, roles=roles)
            return handler
        return decorator

    def put(self, path: str, roles: Optional[Set[Any]] = None):
        def decorator(handler: Callable):
            self.add_route("PUT", path, handler, roles=roles)
            return handler
        return decorator

    def match(self, method: str, path: str) -> Optional[RouteMatch]:
        """Matches method and path against registered routes, extracting path parameters."""
        clean_path = path.rstrip("/")
        if not clean_path:
            clean_path = "/"

        for route_method, regex, param_names, handler, roles in self.routes:
            if route_method != method.upper():
                continue
            match = regex.match(clean_path)
            if match:
                path_params = dict(zip(param_names, match.groups()))
                return RouteMatch(handler=handler, path_params=path_params, roles=roles)
        return None

    def dispatch(
        self,
        method: str,
        path: str,
        body: Optional[Dict[str, Any]] = None,
        query_params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        """
        Dispatches an incoming request to the matching route handler.
        Enforces authentication, authorization, and tenant isolation if configured.
        Returns (status_code, response_dict).
        """
        parsed = urlparse(path)
        route_path = parsed.path
        if not query_params and parsed.query:
            query_params = {k: v[0] if len(v) == 1 else v for k, v in parse_qs(parsed.query).items()}
        query_params = query_params or {}

        match = self.match(method, route_path)
        if not match:
            return 404, {
                "status": "error",
                "message": f"Resource not found: {method} {route_path}",
                "status_code": 404,
            }

        # RBAC and tenant authorization check
        if self.auth_manager is not None and match.roles is not None:
            user, auth_err = self.auth_manager.authenticate(headers)
            if not user:
                return 401, {
                    "status": "error",
                    "message": auth_err or "Unauthorized",
                    "status_code": 401,
                }

            # Tenant boundary check
            target_tenant = None
            if isinstance(body, dict) and "tenant_id" in body and body["tenant_id"]:
                target_tenant = str(body["tenant_id"])
            elif "tenant_id" in query_params and query_params["tenant_id"]:
                target_tenant = str(query_params["tenant_id"])
            elif headers:
                norm_h = {str(k).lower(): str(v) for k, v in headers.items()}
                if "x-tenant-id" in norm_h:
                    target_tenant = norm_h["x-tenant-id"]

            authorized, authz_err = self.auth_manager.authorize(
                user=user,
                allowed_roles=match.roles,
                target_tenant_id=target_tenant,
            )
            if not authorized:
                return 403, {
                    "status": "error",
                    "message": authz_err or "Forbidden",
                    "status_code": 403,
                }

        try:
            response = match.handler(
                path_params=match.path_params,
                body=body or {},
                query_params=query_params,
                headers=headers or {},
            )
            # If handler returns (code, data)
            if isinstance(response, tuple) and len(response) == 2:
                status_code, resp_body = response
            else:
                status_code, resp_body = 200, response

            # If resp_body is a Pydantic model
            if hasattr(resp_body, "model_dump"):
                resp_body = resp_body.model_dump()

            return status_code, resp_body

        except Exception as e:
            return 500, {
                "status": "error",
                "message": f"Internal server error: {str(e)}",
                "status_code": 500,
            }
