#!/usr/bin/env bash
# =========================================================================
# DocuForge AI Production Entrypoint
# Boots high-throughput Document Intelligence ASGI engine
# =========================================================================
set -e

echo "========================================================="
echo "Booting DocuForge AI Multimodal Engine..."
echo "========================================================="

# Ensure runtime storage directories exist
mkdir -p /app/data/uploads /app/models/.paddleocr

echo "Starting server: $@"
exec "$@"
