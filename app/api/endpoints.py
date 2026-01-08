from fastapi import APIRouter, HTTPException, status
from loguru import logger
import time
from typing import Dict

from app.schemas.api_models import (
    SignatureVerificationRequest,
    SignatureVerificationResponse,
    HealthCheckResponse,
    ErrorResponse
)
from app.utils.image_processing import SignaturePreprocessor
from app.models.siamese_network import SignatureVerifier
from app.core.verification_engine import VerificationEngine
import yaml


router = APIRouter()

# Load configuration
with open('config/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Initialize components
preprocessor = SignaturePreprocessor(
    target_size=tuple(config['model']['input_size'])
)

verifier = SignatureVerifier(
    model_path=config['model']['model_path']
)

engine = VerificationEngine(
    acceptance_threshold=config['verification']['acceptance_threshold'],
    rejection_threshold=config['verification']['rejection_threshold'],
    min_confidence=config['verification']['min_confidence_score']
)


@router.post(
    "/verify-signature",
    response_model=SignatureVerificationResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    summary="Verify customer signature",
    description="Verifies a new signature against reference signatures for forgery detection"
)
async def verify_signature(request: SignatureVerificationRequest) -> SignatureVerificationResponse:
    """
    Signature verification endpoint

    Process:
    1. Validate and preprocess all images
    2. Extract features using Siamese CNN
    3. Compare with reference signatures
    4. Apply decision logic with thresholds
    5. Return verification result
    """
    start_time = time.time()

    try:
        logger.info(f"Processing verification request for customer: {request.customer_id}")

        # Validate new signature image
        preprocessor.validate_image(
            request.new_signature_image,
            max_size_mb=config['security']['max_image_size_mb']
        )

        # Preprocess new signature
        new_sig_processed = preprocessor.preprocess(request.new_signature_image)

        # Preprocess reference signatures
        reference_sigs_processed = []
        for ref_sig in request.reference_signatures:
            preprocessor.validate_image(ref_sig, max_size_mb=config['security']['max_image_size_mb'])
            ref_processed = preprocessor.preprocess(ref_sig)
            reference_sigs_processed.append(ref_processed)

        # Verify signature
        similarity_results = verifier.verify_signature(
            new_signature=new_sig_processed,
            reference_signatures=reference_sigs_processed,
            timestamps=request.reference_timestamps
        )

        # Make decision
        decision = engine.make_decision(
            similarity_scores=similarity_results,
            reference_count=len(reference_sigs_processed)
        )

        # Calculate processing time
        processing_time = (time.time() - start_time) * 1000
        decision['processing_time_ms'] = round(processing_time, 2)

        # Audit logging
        audit_log = engine.get_audit_log(
            customer_id=request.customer_id,
            result=decision,
            request_metadata=request.metadata or {}
        )
        logger.info(f"Audit: {audit_log}")

        return SignatureVerificationResponse(**decision)

    except ValueError as e:
        logger.error(f"Validation error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )

    except Exception as e:
        logger.error(f"Verification failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Verification processing error: {str(e)}"
        )


@router.get(
    "/health",
    response_model=HealthCheckResponse,
    summary="Health check",
    description="Check service health and model status"
)
async def health_check() -> HealthCheckResponse:
    """Health check endpoint"""
    return HealthCheckResponse(
        status="healthy",
        model_loaded=verifier.model is not None
    )


@router.get(
    "/config",
    response_model=Dict,
    summary="Get current configuration",
    description="Retrieve current verification thresholds and settings"
)
async def get_config() -> Dict:
    """Get current configuration (excluding sensitive data)"""
    return {
        "verification_thresholds": {
            "acceptance": config['verification']['acceptance_threshold'],
            "rejection": config['verification']['rejection_threshold'],
            "min_confidence": config['verification']['min_confidence_score']
        },
        "preprocessing": config['preprocessing'],
        "model_info": {
            "input_size": config['model']['input_size'],
            "embedding_size": config['model']['embedding_size']
        }
    }

