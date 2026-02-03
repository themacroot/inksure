"""
Pydantic Schemas for API Request/Response Validation
paalazhi
Two paradigms supported:
1. Siamese Verification: Compare test signature against references (requires 2+ images)
2. DaGAM Classification: Classify single signature as genuine/forged (requires 1 image)
"""
from pydantic import BaseModel, Field, field_validator
from typing import List, Optional, Dict, Any
from datetime import datetime


class SignatureReference(BaseModel):
    """Reference signature with optional timestamp"""
    image_base64: str = Field(..., description="Base64 encoded signature image")
    timestamp: Optional[str] = Field(None, description="ISO format timestamp when signature was captured")

    @field_validator('image_base64')
    @classmethod
    def validate_base64(cls, v: str) -> str:
        if not v or len(v) < 100:
            raise ValueError("Invalid base64 image data")
        return v


class VerificationRequest(BaseModel):
    """
    Request schema for Siamese signature verification

    Used with model_type: 'fixed', 'fcn', 'convnext'
    Compares a test signature against reference signatures using embedding similarity.
    """
    customer_id: str = Field(..., description="Unique customer identifier", min_length=3)
    new_signature_image: str = Field(..., description="Base64 encoded new signature image", min_length=100)
    reference_signatures: List[SignatureReference] = Field(
        ...,
        min_length=1,
        max_length=10,
        description="List of reference signatures for comparison"
    )
    model_type: Optional[str] = Field(
        default=None,
        description="""Model type to use for Siamese verification:
        - 'fixed': Original SigNet (resizes to 155x220)
        - 'fcn': Fully Convolutional (no resize, preserves detail) - RECOMMENDED
        - 'convnext': ConvNeXt encoder (modern architecture)
        - 'signet_cnn': SigNet CNN (explicit naming, same as 'fixed')
        - 'signet_fcn': SigNet FCN (explicit naming, same as 'fcn')
        
        For single-image classification, use ClassificationRequest instead.
        If not specified, uses server default (fcn)."""
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Additional metadata (device info, IP, etc.)"
    )

    model_config = {
        "protected_namespaces": (),  # Disable 'model_' namespace protection
        "json_schema_extra": {
            "example": {
                "customer_id": "CUST123456",
                "new_signature_image": "data:image/png;base64,iVBORw0KGgoAAAANS...",
                "reference_signatures": [
                    {
                        "image_base64": "data:image/png;base64,iVBORw0KGgoAAAANS...",
                        "timestamp": "2024-01-01T00:00:00Z"
                    }
                ],
                "model_type": "fcn",
                "metadata": {"device_id": "mobile_app_v2.1"}
            }
        }
    }


class ClassificationRequest(BaseModel):
    """
    Request schema for DaGAM single-image classification

    Based on DaGAM-Trans paper: classifies ONE signature as genuine or forged.
    No reference signatures needed - the model directly predicts authenticity.

    RECOMMENDED for high-value transactions.
    """
    customer_id: str = Field(..., description="Unique customer identifier", min_length=3)
    signature_image: str = Field(..., description="Base64 encoded signature image to classify", min_length=100)
    classifier_type: Optional[str] = Field(
        default="dagam",
        description="""Classifier type to use:
        - 'dagam': DaGAMTransPaper (transformer with global avg pooling) - RECOMMENDED
        - 'simple': SimpleSignatureClassifier (ResNet-18 based)
        If not specified, uses 'dagam'."""
    )
    model_size: Optional[str] = Field(
        default=None,
        description="DaGAM model size: 'small', 'base', or 'large'. If not specified, uses server default."
    )
    threshold: Optional[float] = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Classification threshold. Signatures with genuine probability > threshold are accepted."
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Additional metadata (device info, IP, etc.)"
    )

    model_config = {
        "protected_namespaces": (),  # Disable 'model_' namespace protection
        "json_schema_extra": {
            "example": {
                "customer_id": "CUST123456",
                "signature_image": "data:image/png;base64,iVBORw0KGgoAAAANS...",
                "classifier_type": "dagam",
                "model_size": "base",
                "threshold": 0.5,
                "metadata": {"device_id": "mobile_app_v2.1", "transaction_id": "TXN789"}
            }
        }
    }


class ClassificationResponse(BaseModel):
    """
    Response schema for DaGAM single-image classification

    Returns the classification result: is the signature genuine or forged?
    """
    classification: str = Field(..., description="Classification result: 'genuine' or 'forged'")
    genuine_probability: float = Field(..., ge=0.0, le=1.0, description="Probability that signature is genuine (0-1)")
    forged_probability: float = Field(..., ge=0.0, le=1.0, description="Probability that signature is forged (0-1)")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Classification confidence (max of probabilities)")
    threshold_used: float = Field(..., description="Threshold used for classification")
    recommendation: str = Field(..., description="Human-readable recommendation")
    customer_id: str = Field(..., description="Customer identifier from request")
    timestamp: str = Field(..., description="Timestamp of classification")
    processing_time_ms: Optional[float] = Field(None, description="Processing time in milliseconds")
    classifier_type: str = Field(default="dagam", description="Classifier type used: 'dagam' or 'simple'")
    model_size: str = Field(default="base", description="DaGAM model size used")

    model_config = {
        "protected_namespaces": (),  # Disable 'model_' namespace protection
        "json_schema_extra": {
            "example": {
                "classification": "genuine",
                "genuine_probability": 0.92,
                "forged_probability": 0.08,
                "confidence": 0.92,
                "threshold_used": 0.5,
                "recommendation": "Signature classified as GENUINE with high confidence (92%).",
                "customer_id": "CUST123456",
                "timestamp": "2026-01-30T12:00:00Z",
                "processing_time_ms": 156.3,
                "classifier_type": "dagam",
                "model_size": "base"
            }
        }
    }


class VerificationDetails(BaseModel):
    """Detailed verification information"""
    individual_scores: List[float] = Field(..., description="Similarity scores for each reference")
    reference_count: int = Field(..., description="Number of references used")
    threshold_used: float = Field(..., description="Acceptance threshold applied")
    model_used: str = Field(default="fixed", description="Model type used: 'fixed', 'fcn', or 'convnext'")
    image_resized: bool = Field(default=True, description="Whether images were resized")

    model_config = {"protected_namespaces": ()}


class VerificationResponse(BaseModel):
    """Response schema for signature verification"""
    verification_status: str = Field(..., description="Status: accepted, rejected, or manual_review")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Confidence score (0-1)")
    max_similarity: float = Field(..., ge=0.0, le=1.0, description="Maximum similarity with reference signatures")
    avg_similarity: float = Field(..., ge=0.0, le=1.0, description="Average similarity with reference signatures")
    recommendation: str = Field(..., description="Human-readable recommendation")
    requires_manual_review: bool = Field(..., description="Whether manual review is required")
    all_similarities: List[float] = Field(..., description="Similarity scores with each reference")
    timestamp: str = Field(..., description="Timestamp of verification")
    processing_time_ms: Optional[float] = Field(None, description="Processing time in milliseconds")
    details: Optional[VerificationDetails] = Field(None, description="Additional details")

    model_config = {
        "json_schema_extra": {
            "example": {
                "verification_status": "accepted",
                "confidence_score": 0.92,
                "max_similarity": 0.89,
                "avg_similarity": 0.87,
                "recommendation": "Signature verified successfully. Matches reference signatures.",
                "requires_manual_review": False,
                "all_similarities": [0.89, 0.85],
                "timestamp": "2024-01-09T12:00:00Z",
                "processing_time_ms": 245.5
            }
        }
    }


class HealthResponse(BaseModel):
    """Health check response"""
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether ML model is loaded")
    model_type: str = Field(default="fixed", description="Default model type")
    available_models: List[str] = Field(default=["fixed"], description="List of available Siamese model types")
    classifier_loaded: bool = Field(default=False, description="Whether DaGAM classifier is loaded (recommended for high-value)")
    resize_enabled: bool = Field(default=True, description="Whether image resizing is enabled for default model")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    version: str = Field(default="2.0.0")

    model_config = {"protected_namespaces": ()}

    model_config = {"protected_namespaces": ()}


class ErrorResponse(BaseModel):
    """Error response schema"""
    error: str = Field(..., description="Error type")
    detail: Optional[str] = Field(None, description="Error details")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())

