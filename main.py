"""
SigNet - Enterprise Signature Verification API
Main application entry point
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
import sys
import time
import yaml
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from api.endpoints import router, initialize_services
from api.schemas import ErrorResponse


# Configure logging
logger.remove()
logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
    level="INFO"
)
logger.add(
    "logs/signature_verification.log",
    rotation="100 MB",
    retention="30 days",
    level="INFO"
)


# Load configuration
def load_config():
    """Load configuration from YAML file"""
    config_path = Path(__file__).parent / "config" / "model_config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


# Lifespan event handler
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize services on startup and cleanup on shutdown"""
    # Startup
    print("="*60)
    print("Starting SigNet - Signature Verification API")
    print("="*60)

    try:
        # Load configuration
        config = load_config()
        print("✓ Configuration loaded")

        # Initialize services
        initialize_services(config)
        print("✓ Model and services initialized")

        print("="*60)
        print("API is ready to accept requests")
        print("Documentation: http://localhost:8000/docs")
        print("="*60)

    except Exception as e:
        print(f"✗ Error during startup: {e}")
        raise

    yield

    # Shutdown
    print("Shutting down SigNet API...")


# Initialize FastAPI app
# Initialize FastAPI app
app = FastAPI(
    title="SigNet - Signature Verification API",
    description="""
    Enterprise-grade signature verification system for core banking integration.
    
    Features:
    - Siamese CNN-based signature verification
    - Multi-reference comparison with time decay
    - Adaptive thresholding for forgery detection
    - Comprehensive audit logging
    - Mobile-optimized image preprocessing
    
    Use Cases:
    - Customer signature verification in core banking systems
    - Mobile banking signature updates
    - Fraud detection and prevention
    - Regulatory compliance and audit trail
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)


# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()

    logger.info(f"Incoming request: {request.method} {request.url.path}")

    response = await call_next(request)

    process_time = (time.time() - start_time) * 1000
    logger.info(f"Completed in {process_time:.2f}ms with status {response.status_code}")

    return response


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "InternalServerError",
            "message": "An unexpected error occurred",
            "detail": str(exc)
        }
    )



# Include routers
app.include_router(router)


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "service": "SigNet - Signature Verification API",
        "version": "1.0.0",
        "status": "operational",
        "documentation": "/docs",
        "endpoints": {
            "health": "/api/v1/health",
            "verify": "/api/v1/verify-signature",
            "history": "/api/v1/customer/{customer_id}/history",
            "metrics": "/api/v1/metrics"
        }
    }


if __name__ == "__main__":
    # Run the application
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Set to False in production
        log_level="info"
    )
