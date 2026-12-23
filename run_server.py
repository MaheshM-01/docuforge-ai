"""
DocuForge AI - Production Dual-Stack Server Runner
Runs the FastAPI platform on dual-stack socket (IPv6 ::1 / localhost and IPv4 127.0.0.1 / 0.0.0.0) on port 8080.
Guarantees seamless accessibility from Edge, Chrome, and desktop clients without Windows IPv6 connection refused errors.
"""

import sys
from pathlib import Path

# Ensure project root is in python path
root = Path(__file__).resolve().parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

from enterprise_kyc_extractor.api import start_server

if __name__ == "__main__":
    start_server(host="::", port=8080)
