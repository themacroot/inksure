from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
from datetime import datetime


class SignatureVerificationRequest(BaseModel):
    """Request model for signature verification"""

    customer_id: str = Field(..., description="Unique customer identifier")
    new_signature_image: str = Field(..., description="Base64 encoded new signature image")
    reference_signatures: List[str] = Field(
        ...,
        min_items=1,
        max_items=5,
        description="List of base64 encoded reference signatures"
    )
    reference_timestamps: Optional[List[float]] = Field(
        None,
        description="Optional timestamps for each reference (Unix epoch)"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default_factory=dict,
        description="Additional metadata (e.g., device info, location)"
    )

    @validator('reference_timestamps')
    def validate_timestamps(cls, v, values):
        if v is not None and 'reference_signatures' in values:
            if len(v) != len(values['reference_signatures']):
                raise ValueError("Timestamps count must match reference signatures count")
        return v

    class Config:
        schema_extra = {
            "example": {
                "customer_id": "CUST123456",
                "new_signature_image": "data:image/png;base64,iVBORw0KGgoAAAANS...",
                "reference_signatures": [
                    "data:image/png;base64,iVBORw0KGgoAAAANS...",
                    "data:image/png;base64,iVBORw0KGgoAAAANS..."
                ],
                "reference_timestamps": [1698765432.0, 1696173432.0],
                "metadata": {
                    "device_id": "mobile_app_v2.1",
                    "ip_address": "192.168.1.100"
                }
            }
        }


class VerificationDetails(BaseModel):
    """Detailed verification information"""

    individual_scores: List[float] = Field(..., description="Similarity scores for each reference")
    reference_count: int = Field(..., description="Number of references used")
    threshold_used: float = Field(..., description="Acceptance threshold applied")


class SignatureVerificationResponse(BaseModel):
    """Response model for signature verification"""

    verification_status: str = Field(
        ...,
        description="Status: accepted, rejected, or manual_review"
    )
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Confidence in decision")
    similarity_score: float = Field(..., ge=0.0, le=1.0, description="Maximum similarity score")
    average_similarity: float = Field(..., ge=0.0, le=1.0, description="Average similarity across references")
    recommendation: str = Field(..., description="Action recommendation")
    details: VerificationDetails = Field(..., description="Detailed scoring information")
    processing_time_ms: Optional[float] = Field(None, description="Processing time in milliseconds")

    class Config:
        schema_extra = {
            "example": {
                "verification_status": "accepted",
                "confidence_score": 0.9234,
                "similarity_score": 0.8876,
                "average_similarity": 0.8654,
                "recommendation": "Signature verified successfully. Proceed with update.",
                "details": {
                    "individual_scores": [0.8876, 0.8432],
                    "reference_count": 2,
                    "threshold_used": 0.85
                },
                "processing_time_ms": 245.67
            }
        }


class HealthCheckResponse(BaseModel):
    """Health check response"""

    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether ML model is loaded")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    version: str = Field(default="1.0.0")


class ErrorResponse(BaseModel):
    """Error response model"""

    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    timestamp: datetime = Field(default_factory=datetime.utcnow)

