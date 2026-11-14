"""
DocuForge Enterprise Telecom KYC - Migration Runner Utility
Enables automated schema upgrades during deployment or CI/CD runs.
"""

from pathlib import Path
import logging
from alembic.config import Config
from alembic import command

logger = logging.getLogger("DocuForge.Migrations")


def run_upgrade_head() -> None:
    """Runs Alembic 'upgrade head' programmatically."""
    docuforge_root = Path(__file__).resolve().parent.parent.parent
    alembic_ini_path = docuforge_root / "alembic.ini"

    if not alembic_ini_path.exists():
        raise FileNotFoundError(f"Alembic configuration not found at {alembic_ini_path}")

    alembic_cfg = Config(str(alembic_ini_path))
    alembic_cfg.set_main_option("script_location", str(docuforge_root / "alembic"))

    logger.info("Running database schema migration to head...")
    command.upgrade(alembic_cfg, "head")
    logger.info("Database schema upgrade complete.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_upgrade_head()
