@echo off
REM Standalone 1-Click Launch Script for Windows
echo ========================================================
echo Starting DocuForge Telecom KYC Appliance...
echo ========================================================
set PYTHONPATH=%~dp0..;%PYTHONPATH%
set PYTHONIOENCODING=utf-8
python -m uvicorn enterprise_kyc_extractor.api:app --host 0.0.0.0 --port 8005 --reload

