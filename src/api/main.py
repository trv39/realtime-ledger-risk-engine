"""Default ASGI entrypoint for running the banking ledger API with uvicorn."""

from src.api.app import create_app

app = create_app()
