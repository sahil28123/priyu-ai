"""`python -m app [--reload]` starts the API on HOST/PORT from .env."""

import sys

import uvicorn

from .config import config

if __name__ == "__main__":
    reload = "--reload" in sys.argv
    uvicorn.run("app.main:app", host=config.host, port=config.port, reload=reload,
                reload_dirs=["app"] if reload else None, log_level=config.log_level.lower())
