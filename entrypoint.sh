#!/usr/bin/env bash
# =========================================================================
# DocuForge AI Production Entrypoint
# Executes automated DB migrations and boots high-throughput ASGI engine
# =========================================================================
set -e

echo "========================================================="
echo "🚀 Booting DocuForge AI Appliance Container..."
echo "========================================================="

# 1. Database Migrations
echo "📦 Running Alembic schema migrations..."
if [ -f "alembic.ini" ]; then
    alembic upgrade head
    echo "✅ Database schema up to date."
else
    echo "⚠️ alembic.ini not found, skipping migration."
fi

# 2. Optional Seeding for Demo / Testing environments
if [ "${SEED_DATABASE,,}" = "true" ] || [ "${SEED_DATABASE}" = "1" ]; then
    echo "🌱 Seeding initial records and HITL queue items..."
    python -m enterprise_kyc_extractor.database.seed || echo "⚠️ Seeding skipped or already initialized."
fi

# 3. Ensure storage directories exist with proper write permissions
mkdir -p /app/data/uploads /app/enterprise_kyc_extractor/output/evidence /app/enterprise_kyc_extractor/uploads

echo "🎯 Starting server: $@"
exec "$@"
