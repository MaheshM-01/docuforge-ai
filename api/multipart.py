"""
Universal AI Document Intelligence Platform — Multipart Form Data Parser
Zero-dependency multipart/form-data parser for Python 3.13 without cgi.
"""

import re
from typing import Dict, Tuple, Optional, Any


def extract_boundary(content_type_header: str) -> Optional[str]:
    """Extracts multipart boundary string from Content-Type header."""
    if not content_type_header:
        return None
    match = re.search(r'boundary=([^;]+)', content_type_header, re.IGNORECASE)
    if not match:
        return None
    boundary = match.group(1).strip()
    if (boundary.startswith('"') and boundary.endswith('"')) or (boundary.startswith("'") and boundary.endswith("'")):
        boundary = boundary[1:-1]
    return boundary


def parse_multipart_data(
    body: bytes,
    boundary: str,
) -> Tuple[Dict[str, str], Dict[str, Tuple[str, bytes, str]]]:
    """
    Parses multipart body bytes into fields and files.
    Returns:
        fields: Dict[str, str] (form text fields)
        files: Dict[str, (filename, bytes_content, content_type)]
    """
    fields: Dict[str, str] = {}
    files: Dict[str, Tuple[str, bytes, str]] = {}

    delimiter = b"--" + boundary.encode("utf-8")
    parts = body.split(delimiter)

    for part in parts:
        clean_part = part.strip()
        if not clean_part or clean_part == b"--":
            continue

        if b"\r\n\r\n" in part:
            header_bytes, payload = part.split(b"\r\n\r\n", 1)
        elif b"\n\n" in part:
            header_bytes, payload = part.split(b"\n\n", 1)
        else:
            continue

        if payload.endswith(b"\r\n"):
            payload = payload[:-2]
        elif payload.endswith(b"\n"):
            payload = payload[:-1]

        header_text = header_bytes.decode("utf-8", errors="replace")

        # Parse field name
        cd_match = re.search(r'name=["\']?([^"\';\r\n]+)["\']?', header_text)
        if not cd_match:
            continue
        field_name = cd_match.group(1)

        # Parse filename if file part
        fn_match = re.search(r'filename=["\']?([^"\';\r\n]+)["\']?', header_text)
        ct_match = re.search(r'Content-Type:\s*([^\r\n;]+)', header_text, re.IGNORECASE)

        if fn_match:
            filename = fn_match.group(1)
            content_type = ct_match.group(1).strip() if ct_match else "application/octet-stream"
            files[field_name] = (filename, payload, content_type)
        else:
            fields[field_name] = payload.decode("utf-8", errors="replace").strip()

    return fields, files
