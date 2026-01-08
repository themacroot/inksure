"""
FastAPI endpoints for signature verification API
"""
from fastapi import APIRouter, HTTPException, status, Request
from fastapi.responses import JSONResponse
import time
from datetime import datetime
from typing import Optional
import torch

from .schemas import (
    VerificationRequest,
    VerificationResponse,
    HealthResponse
)
from models.siamese_model import SiameseNetwork, load_model
from models.preprocessing import SignaturePreprocessor
from utils.verification_engine import VerificationEngine
from utils.audit_logger import AuditLogger
import yaml


# Create router
router = APIRouter(prefix="/api/v1", tags=["signature-verification"])

# Global variables (initialized in main.py)
model: Optional[SiameseNetwork] = None
preprocessor: Optional[SignaturePreprocessor] = None
verification_engine: Optional[VerificationEngine] = None
audit_logger: Optional[AuditLogger] = None
config: Optional[dict] = None


def initialize_services(cfg: dict):
    """Initialize all services with configuration"""
    global model, preprocessor, verification_engine, audit_logger, config

    config = cfg

    # Initialize model
    model = load_model(
        embedding_dim=config['model']['embedding_dim'],
        dropout=config['model']['dropout']
    )

    # Initialize preprocessor
    preprocessor = SignaturePreprocessor(
        target_size=tuple(config['preprocessing']['target_size']),
        grayscale=config['preprocessing']['grayscale'],
        normalize=config['preprocessing']['normalize'],
        denoise=config['preprocessing']['denoise'],
        binarize=config['preprocessing']['binarize'],
        contrast_enhance=config['preprocessing']['contrast_enhance']
    )

    # Initialize verification engine
    verification_engine = VerificationEngine(
        similarity_threshold=config['verification']['similarity_threshold'],
        manual_review_threshold=config['verification']['manual_review_threshold'],
        max_reference_signatures=config['verification']['max_reference_signatures'],
        time_decay_factor=config['verification']['time_decay_factor']
    )

    # Initialize audit logger
    audit_logger = AuditLogger(
        enable_audit_trail=config['security']['enable_audit_trail']
    )


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint
    """
    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        timestamp=datetime.now().isoformat(),
        version="1.0.0"
    )


@router.post("/verify-signature", response_model=VerificationResponse)
async def verify_signature(request: VerificationRequest, http_request: Request):
    """
    Verify a signature against reference signatures

    This endpoint:
    1. Validates and preprocesses the new signature
    2. Preprocesses all reference signatures
    3. Extracts embeddings using the Siamese CNN
    4. Calculates similarity scores with time decay
    5. Makes verification decision
    6. Logs attempt for audit trail

    Returns verification result with confidence score and recommendation
    """
    start_time = time.time()

    try:
        # Validate services are initialized
        if model is None or preprocessor is None or verification_engine is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Service not initialized. Please try again."
            )

        # Security checks
        if len(request.reference_signatures) > config['verification']['max_reference_signatures']:
            audit_logger.log_security_event(
                event_type="excessive_references",
                customer_id=request.customer_id,
                details={"reference_count": len(request.reference_signatures)}
            )

        # Preprocess new signature
        try:
            new_signature_tensor = preprocessor.preprocess_to_tensor(request.new_signature_image)
        except Exception as e:
            audit_logger.log_error(
                customer_id=request.customer_id,
                error_type="preprocessing_error",
                error_message=f"Failed to preprocess new signature: {str(e)}"
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid signature image format: {str(e)}"
            )

        # Preprocess reference signatures
        reference_tensors = []
        timestamps = []

        for idx, ref_sig in enumerate(request.reference_signatures):
            try:
                ref_tensor = preprocessor.preprocess_to_tensor(ref_sig.image_base64)
                reference_tensors.append(ref_tensor)
                timestamps.append(ref_sig.timestamp)
            except Exception as e:
                audit_logger.log_error(
                    customer_id=request.customer_id,
                    error_type="preprocessing_error",
                    error_message=f"Failed to preprocess reference signature {idx}: {str(e)}"
                )
                # Continue with other references
                continue

        if len(reference_tensors) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No valid reference signatures provided"
            )

        # Extract embeddings
        with torch.no_grad():
            new_embedding = model.get_embedding(new_signature_tensor)
            reference_embeddings = [
                model.get_embedding(ref_tensor)
                for ref_tensor in reference_tensors
            ]

        # Perform verification
        verification_result = verification_engine.verify(
            model=model,
            new_signature_embedding=new_embedding,
            reference_embeddings=reference_embeddings,
            timestamps=timestamps
        )

        # Calculate processing time
        processing_time = (time.time() - start_time) * 1000  # ms

        # Prepare response
        response = VerificationResponse(
            verification_status=verification_result.status,
            confidence_score=verification_result.confidence_score,
            max_similarity=verification_result.max_similarity,
            avg_similarity=verification_result.avg_similarity,
            recommendation=verification_result.recommendation,
            requires_manual_review=verification_result.requires_manual_review,
            all_similarities=verification_result.all_similarities,
            timestamp=verification_result.timestamp,
            processing_time_ms=processing_time
        )

        # Log verification attempt
        if config['api']['log_all_attempts']:
            client_ip = http_request.client.host if http_request.client else "unknown"
            audit_logger.log_verification_attempt(
                customer_id=request.customer_id,
                verification_result=response.dict(),
                request_metadata={
                    "ip_address": client_ip,
                    "processing_time_ms": processing_time,
                    "reference_count": len(reference_tensors),
                    **(request.metadata or {})
                }
            )

        return response

    except HTTPException:
        raise
    except Exception as e:
        # Log unexpected errors
        if audit_logger:
            audit_logger.log_error(
                customer_id=request.customer_id if request else "unknown",
                error_type="unexpected_error",
                error_message=str(e),
                stack_trace=str(e.__traceback__)
            )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}"
        )


@router.get("/customer/{customer_id}/history")
async def get_verification_history(customer_id: str, limit: int = 10):
    """
    Retrieve verification history for a customer

    Args:
        customer_id: Customer identifier
        limit: Maximum number of records to return (default: 10)
    """
    if audit_logger is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Audit logging not enabled"
        )

    try:
        history = audit_logger.get_customer_history(customer_id, limit)
        return {
            "customer_id": customer_id,
            "history": history,
            "total_records": len(history),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving history: {str(e)}"
        )


@router.get("/metrics")
async def get_metrics():
    """
    Get system metrics and statistics
    """
    return {
        "model": {
            "type": "Siamese CNN",
            "embedding_dim": config['model']['embedding_dim'] if config else None,
            "loaded": model is not None
        },
        "thresholds": {
            "acceptance": config['verification']['similarity_threshold'] if config else None,
            "manual_review": config['verification']['manual_review_threshold'] if config else None
        },
        "timestamp": datetime.now().isoformat()
    }

