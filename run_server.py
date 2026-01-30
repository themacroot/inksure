#!/usr/bin/env python3
"""
InkSure - Main Application Entry Point
Starts the FastAPI server for signature verification
"""
import uvicorn
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from inksure.serving.app import create_app
from inksure.config import get_settings


def main():
    """Main entry point for the API server"""
    config_path = "config/config.yaml"

    # Load settings
    if Path(config_path).exists():
        from inksure.config import Settings
        settings = Settings.from_yaml(config_path)
    else:
        settings = get_settings()

    # Create app
    app = create_app(settings=settings)

    # Run server
    uvicorn.run(
        app,
        host=settings.api.host,
        port=settings.api.port,
        log_level=settings.logging.level.lower()
    )


if __name__ == "__main__":
    main()

