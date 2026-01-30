"""
FastAPI Application Factory
Creates and configures the FastAPI application
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
import sys
from pathlib import Path
from typing import Optional

from .endpoints import router, initialize_services
from ..config import Settings, get_settings


def setup_logging(settings: Settings):
    """Configure application logging"""
    logger.remove()

    # Console logging
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
        level=settings.logging.level
    )

    # File logging
    log_path = Path(settings.logging.log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger.add(
        settings.logging.log_path,
        rotation=settings.logging.rotation,
        retention=settings.logging.retention,
        level=settings.logging.level
    )


def create_app(
    config_path: Optional[str] = None,
    settings: Optional[Settings] = None
) -> FastAPI:
    """
    Create and configure FastAPI application

    Args:
        config_path: Path to configuration YAML file
        settings: Pre-configured Settings object

    Returns:
        Configured FastAPI application
    """
    # Load settings
    if settings is None:
        if config_path and Path(config_path).exists():
            settings = Settings.from_yaml(config_path)
        else:
            settings = get_settings(config_path)

    # Setup logging
    setup_logging(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """Manage application lifecycle"""
        # Startup
        logger.info("=" * 60)
        logger.info("Starting InkSure - Signature Verification API")
        logger.info("=" * 60)

        try:
            initialize_services(settings)
            logger.info("✓ Model and services initialized")
            logger.info("=" * 60)
            logger.info(f"API is ready at http://{settings.api.host}:{settings.api.port}")
            logger.info(f"Documentation: http://{settings.api.host}:{settings.api.port}/docs")
            logger.info("=" * 60)
        except Exception as e:
            logger.error(f"✗ Error during startup: {e}")
            raise

        yield

        # Shutdown
        logger.info("Shutting down InkSure API...")

    # Create FastAPI app
    app = FastAPI(
        title="InkSure - Signature Verification API",
        description="""
        Enterprise-grade signature verification system based on SigNet (Convolutional Siamese Network).
        
        ## Features
        - **Siamese CNN-based verification**: Deep learning model trained on signature pairs
        - **Multi-reference comparison**: Compare against multiple reference signatures
        - **Time-decay weighting**: More recent signatures get higher weight
        - **Adaptive thresholding**: Three-tier decision (accept/reject/manual review)
        - **Audit logging**: Comprehensive logging for compliance
        
        ## Use Cases
        - Customer signature verification in banking systems
        - Mobile banking signature updates
        - Fraud detection and prevention
        - Regulatory compliance
        
        ## API Endpoints
        - `POST /api/v1/verify-signature`: Verify a signature against references
        - `GET /api/v1/health`: Health check endpoint
        """,
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan
    )

    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include router
    app.include_router(router)

    # Exception handlers
    @app.exception_handler(Exception)
    async def global_exception_handler(request, exc):
        logger.error(f"Unhandled exception: {exc}")
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error",
                "detail": str(exc)
            }
        )

    return app


# Default application instance
def get_app() -> FastAPI:
    """Get the default application instance"""
    config_path = "config/config.yaml"
    return create_app(config_path=config_path)

