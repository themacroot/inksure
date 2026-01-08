"""
Pydantic schemas for API request/response validation
"""
from pydantic import BaseModel, Field, validator
from typing import List, Optional
from datetime import datetime


class SignatureReference(BaseModel):
    """Reference signature with optional timestamp"""
    image_base64: str = Field(..., description="Base64 encoded signature image")
    timestamp: Optional[str] = Field(None, description="ISO format timestamp when signature was captured")

    @validator('image_base64')
    def validate_base64(cls, v):
        if not v or len(v) < 100:
            raise ValueError("Invalid base64 image data")
        return v


class VerificationRequest(BaseModel):
    """Request schema for signature verification"""
    customer_id: str = Field(..., description="Unique customer identifier")
    new_signature_image: str = Field(..., description="Base64 encoded new signature image")
    reference_signatures: List[SignatureReference] = Field(
        ...,
        min_items=1,
        max_items=10,
        description="List of reference signatures for comparison"
    )
    metadata: Optional[dict] = Field(None, description="Additional metadata (device info, IP, etc.)")

    @validator('customer_id')
    def validate_customer_id(cls, v):
        if not v or len(v) < 3:
            raise ValueError("Customer ID must be at least 3 characters")
        return v

    @validator('new_signature_image')
    def validate_new_signature(cls, v):
        if not v or len(v) < 100:
            raise ValueError("Invalid signature image data")
        return v


class VerificationResponse(BaseModel):
    """Response schema for signature verification"""
    verification_status: str = Field(..., description="Status: accepted, rejected, or manual_review")
    confidence_score: float = Field(..., description="Confidence score (0-1)")
    max_similarity: float = Field(..., description="Maximum similarity score with reference signatures")
    avg_similarity: float = Field(..., description="Average similarity score with reference signatures")
    recommendation: str = Field(..., description="Human-readable recommendation")
    requires_manual_review: bool = Field(..., description="Whether manual review is required")
    all_similarities: List[float] = Field(..., description="Similarity scores with each reference")
    timestamp: str = Field(..., description="Timestamp of verification")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")


class HealthResponse(BaseModel):
    """Health check response"""
    model_config = {"protected_namespaces": ()}

    status: str
    model_loaded: bool
    timestamp: str
    version: str


class ErrorResponse(BaseModel):
    """Error response schema"""
    error: str
    detail: Optional[str] = None
    timestamp: str

