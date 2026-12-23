import os

# Disable API authentication by default for existing unit & verification tests.
# Dedicated security tests explicitly enable authentication with auth_enabled=True.
os.environ.setdefault("DOCUFORGE_AUTH_ENABLED", "false")
