"""
Universal AI Document Intelligence Platform — Production WSGI HTTP Server
Sprint 4 Implementation:
  - Standard-library WSGI HTTP server using wsgiref.simple_server
  - Direct request translation: headers, JSON, multipart/form-data streams
  - Signal handling for graceful shutdown (SIGINT, SIGTERM)
  - CLI runner: python -m api.server --port 8000 --host 0.0.0.0
"""

import sys
import json
import signal
import argparse
from typing import Dict, Any, Optional
from wsgiref.simple_server import make_server, WSGIServer

from api.app import DocuForgeAPIApp
from configs.logging_config import logger
from configs.settings import settings


HTTP_STATUS_MESSAGES = {
    200: "200 OK",
    201: "201 Created",
    204: "204 No Content",
    400: "400 Bad Request",
    401: "401 Unauthorized",
    403: "403 Forbidden",
    404: "404 Not Found",
    405: "405 Method Not Allowed",
    413: "413 Payload Too Large",
    422: "422 Unprocessable Entity",
    500: "500 Internal Server Error",
}


def create_wsgi_app(api_app: Optional[DocuForgeAPIApp] = None):
    """Factory returning a standard WSGI callable wrapping DocuForgeAPIApp."""
    app_instance = api_app or DocuForgeAPIApp()

    def wsgi_application(environ, start_response):
        method = environ.get("REQUEST_METHOD", "GET").upper()
        path = environ.get("PATH_INFO", "/")
        query_string = environ.get("QUERY_STRING", "")

        # Extract HTTP headers
        headers: Dict[str, str] = {}
        for key, value in environ.items():
            if key.startswith("HTTP_"):
                header_name = key[5:].replace("_", "-").title()
                headers[header_name] = value
            elif key in ("CONTENT_TYPE", "CONTENT_LENGTH"):
                header_name = key.replace("_", "-").title()
                headers[header_name] = value

        # Read request body
        body = None
        try:
            content_length = int(environ.get("CONTENT_LENGTH", 0) or 0)
        except (ValueError, TypeError):
            content_length = 0

        if content_length > 0 and "wsgi.input" in environ:
            raw_body = environ["wsgi.input"].read(content_length)
            content_type = headers.get("Content-Type", "")

            if "application/json" in content_type:
                try:
                    body = json.loads(raw_body.decode("utf-8"))
                except Exception:
                    body = {}
            else:
                # Raw binary bytes (for multipart/form-data or binary uploads)
                body = raw_body

        # Full URL path with query string if present
        request_path = f"{path}?{query_string}" if query_string else path

        # Dispatch request through REST router
        status_code, resp_body = app_instance.handle_request(
            method=method,
            path=request_path,
            body=body,
            headers=headers,
        )

        status_text = HTTP_STATUS_MESSAGES.get(status_code, f"{status_code} Unknown")
        if isinstance(resp_body, str) and ("<html" in resp_body.lower() or "<!doctype" in resp_body.lower()):
            response_bytes = resp_body.encode("utf-8")
            content_type = "text/html; charset=utf-8"
        else:
            response_bytes = json.dumps(resp_body, default=str).encode("utf-8")
            content_type = "application/json; charset=utf-8"

        response_headers = [
            ("Content-Type", content_type),
            ("Content-Length", str(len(response_bytes))),
            ("X-Content-Type-Options", "nosniff"),
            ("Access-Control-Allow-Origin", "*"),
            ("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key, X-Tenant-ID"),
            ("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS"),
        ]

        start_response(status_text, response_headers)
        return [response_bytes]

    return wsgi_application


def run_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    api_app: Optional[DocuForgeAPIApp] = None,
) -> None:
    """Runs the WSGI HTTP server with graceful shutdown handling."""
    wsgi_app = create_wsgi_app(api_app=api_app)
    server: WSGIServer = make_server(host, port, wsgi_app)

    def shutdown_handler(signum, frame):
        logger.info("Received termination signal %d. Shutting down server...", signum)
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    logger.info("DocuForge AI HTTP Server running on http://%s:%d", host, port)
    print(f"DocuForge AI Server listening on http://{host}:{port}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Server stopped by user interrupt.")
    finally:
        server.server_close()
        logger.info("Server socket closed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DocuForge AI REST API Server")
    parser.add_argument("--host", default=settings.HOST, help="Host interface to bind to")
    parser.add_argument("--port", type=int, default=settings.PORT, help="Port to listen on")
    args = parser.parse_args()

    run_server(host=args.host, port=args.port)
