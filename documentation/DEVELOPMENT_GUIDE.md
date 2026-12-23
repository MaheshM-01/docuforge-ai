# 🛠️ Development & Operational Guide

## 1. Virtual Environment Setup (Windows)

```powershell
# Navigate to workspace
cd "<PROJECT_ROOT>"

# Activate the virtual environment
.venv\Scripts\Activate.ps1

# Verify Python version
python --version  # Python 3.13.x

# Verify pip version
pip --version
```

## 2. Environment Variables Configuration
The application reads configuration from `.env` with automatic fallback to defaults in `configs/settings.py`:
```powershell
# Copy template to .env
Copy-Item .env.example .env
```

## 3. Running Test Suites
```powershell
# Run the Phase 1 environment test suite
python -m pytest tests/test_environment.py -v

# Run the Phase 2 ingestion gateway test suite
python -m pytest tests/test_ingestion.py -v

# Run the Phase 3 document & page classification test suite
python -m pytest tests/test_classification.py -v

# Run the Phase 4 computer vision preprocessing test suite
python -m pytest tests/test_preprocessing.py -v

# Run complete regression test suite
python -m pytest tests/ -v
```

## 4. Coding Standards & Conventions
- **PEP 8 Compliance:** All code formatted with strict PEP 8 styling.
- **Type Annotations:** Explicit Python type hints (`Optional`, `Union`, `List`, `Dict`, `Tuple`).
- **Pydantic v2:** Used for data transfer objects (DTOs) and configuration settings.
- **Structured Logging:** Use `from configs.logging_config import logger` rather than raw `print()` statements.
- **Error Handling:** Graceful exception handling with domain-specific exceptions.
