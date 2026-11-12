#!/usr/bin/env bash
# Standalone 1-Click Launch Script for Linux / Unix
set -e
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd):$PYTHONPATH"
export PYTHONIOENCODING=utf-8
echo "========================================================"
echo "Starting DocuForge Telecom KYC Appliance..."
echo "========================================================"
python3 -m uvicorn enterprise_kyc_extractor.api:app --host 0.0.0.0 --port 8005 --reload

