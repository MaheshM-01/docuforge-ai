"""
DocuForge Telecom KYC Engine - Standalone Microservice Bootstrap
Ensures transparent module resolution whether executed standalone from inside
this directory or imported as a subpackage from the SaaS monorepo.
"""

import sys
import types
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent

# Ensure current directory is on sys.path
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

# Ensure 'enterprise_kyc_extractor' is always registered in sys.modules
if "enterprise_kyc_extractor" not in sys.modules:
    try:
        import enterprise_kyc_extractor
    except ImportError:
        _mod = types.ModuleType("enterprise_kyc_extractor")
        _mod.__path__ = [str(CURRENT_DIR)]
        _mod.__file__ = str(CURRENT_DIR / "__init__.py")
        sys.modules["enterprise_kyc_extractor"] = _mod
