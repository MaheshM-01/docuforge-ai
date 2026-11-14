"""
Pytest configuration and environment bootstrapping for Enterprise KYC Extractor.
"""

import sys
from pathlib import Path

# Load standalone bootstrap
try:
    from enterprise_kyc_extractor import _bootstrap
except ImportError:
    import _bootstrap
