"""
Signature Verification Engine
Handles multi-reference comparison with time decay and adaptive thresholds
"""
import torch
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
from datetime import datetime
from dataclasses import dataclass, field
from enum import Enum
from loguru import logger

# Import from new modular structure
from ..models.siamese import SiameseNetwork, SiameseNetworkFCN, SiameseNetworkConvNeXt

# Type alias for any Siamese model
SiameseModel = Union[SiameseNetwork, SiameseNetworkFCN, SiameseNetworkConvNeXt]


class VerificationStatus(str, Enum):
    """Verification status enumeration"""
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    MANUAL_REVIEW = "manual_review"


@dataclass
class VerificationResult:
    """Result of signature verification"""
    status: VerificationStatus
    confidence_score: float
    max_similarity: float
    avg_similarity: float
    recommendation: str
    all_similarities: List[float]
    requires_manual_review: bool
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    processing_time_ms: Optional[float] = None

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'verification_status': self.status.value,
            'confidence_score': round(self.confidence_score, 4),
            'max_similarity': round(self.max_similarity, 4),
            'avg_similarity': round(self.avg_similarity, 4),
            'recommendation': self.recommendation,
            'all_similarities': [round(s, 4) for s in self.all_similarities],
            'requires_manual_review': self.requires_manual_review,
            'timestamp': self.timestamp,
            'processing_time_ms': self.processing_time_ms
        }


class VerificationEngine:
    """
    Advanced verification engine with multiple reference comparison
    and time-decay based adaptive thresholding
    """

    def __init__(
        self,
        acceptance_threshold: float = 0.85,
        rejection_threshold: float = 0.60,
        manual_review_threshold: float = 0.70,
        max_reference_signatures: int = 5,
        time_decay_factor: float = 0.95,
        min_confidence: float = 0.50
    ):
        """
        Initialize verification engine

        Args:
            acceptance_threshold: Minimum similarity for automatic acceptance
            rejection_threshold: Maximum similarity for automatic rejection
            manual_review_threshold: Threshold between rejection and manual review
            max_reference_signatures: Maximum references to compare
            time_decay_factor: Weight decay per month for older signatures
            min_confidence: Minimum confidence for acceptance
        """
        self.acceptance_threshold = acceptance_threshold
        self.rejection_threshold = rejection_threshold
        self.manual_review_threshold = manual_review_threshold
        self.max_reference_signatures = max_reference_signatures
        self.time_decay_factor = time_decay_factor
        self.min_confidence = min_confidence

    def calculate_age_weight(self, timestamp: Optional[str] = None) -> float:
        """
        Calculate weight based on signature age
        More recent signatures get higher weight

        Args:
            timestamp: ISO format timestamp of signature

        Returns:
            Weight factor (0.5-1.0)
        """
        if timestamp is None:
            return 1.0

        try:
            # Parse timestamp
            if timestamp.endswith('Z'):
                timestamp = timestamp[:-1] + '+00:00'
            sig_date = datetime.fromisoformat(timestamp)
            current_date = datetime.now()

            # Calculate months difference
            months_diff = (
                (current_date.year - sig_date.year) * 12 +
                (current_date.month - sig_date.month)
            )

            # Apply exponential decay
            weight = self.time_decay_factor ** max(0, months_diff)

            # Minimum weight of 0.5
            return max(0.5, weight)

        except Exception as e:
            logger.warning(f"Failed to parse timestamp '{timestamp}': {e}")
            return 1.0

    def calculate_similarities(
        self,
        model: SiameseModel,
        new_signature_embedding: torch.Tensor,
        reference_embeddings: List[torch.Tensor],
        timestamps: Optional[List[str]] = None
    ) -> Tuple[List[float], List[float]]:
        """
        Calculate similarity scores with all reference signatures

        Args:
            model: Siamese network model
            new_signature_embedding: Embedding of new signature
            reference_embeddings: List of reference signature embeddings
            timestamps: Optional timestamps for time decay

        Returns:
            Tuple of (raw_similarities, weighted_similarities)
        """
        raw_similarities = []
        weighted_similarities = []

        if timestamps is None:
            timestamps = [None] * len(reference_embeddings)

        for ref_embedding, timestamp in zip(reference_embeddings, timestamps):
            # Calculate cosine similarity
            similarity = model.calculate_similarity(
                new_signature_embedding,
                ref_embedding
            ).item()

            raw_similarities.append(similarity)

            # Apply time decay
            age_weight = self.calculate_age_weight(timestamp)
            weighted_score = similarity * age_weight
            weighted_similarities.append(weighted_score)

        return raw_similarities, weighted_similarities

    def _calculate_confidence(
        self,
        similarities: List[float],
        max_similarity: float
    ) -> float:
        """
        Calculate confidence based on score consistency
        Higher confidence if multiple references agree
        """
        if len(similarities) == 1:
            return max_similarity

        import statistics
        std_dev = statistics.stdev(similarities) if len(similarities) > 1 else 0

        # Lower std_dev = higher confidence
        consistency_factor = 1.0 - min(std_dev, 0.3)

        # Combine max score with consistency
        confidence = max_similarity * (0.7 + 0.3 * consistency_factor)

        return min(confidence, 1.0)

    def make_decision(
        self,
        similarities: List[float],
        weighted_similarities: Optional[List[float]] = None
    ) -> VerificationResult:
        """
        Make verification decision based on similarity scores

        Args:
            similarities: Raw similarity scores
            weighted_similarities: Time-weighted similarity scores (optional)

        Returns:
            VerificationResult object
        """
        # Use weighted similarities if provided, otherwise use raw
        scores = weighted_similarities if weighted_similarities else similarities

        max_similarity = max(scores)
        avg_similarity = float(np.mean(scores))
        confidence = self._calculate_confidence(scores, max_similarity)

        # Decision logic
        if max_similarity >= self.acceptance_threshold and confidence >= self.min_confidence:
            status = VerificationStatus.ACCEPTED
            recommendation = "Signature verified successfully. Matches reference signatures."
            requires_manual_review = False

        elif max_similarity < self.rejection_threshold:
            status = VerificationStatus.REJECTED
            recommendation = f"Signature does not match reference. Potential forgery detected (similarity: {max_similarity:.2f})."
            requires_manual_review = False

        elif max_similarity < self.manual_review_threshold:
            status = VerificationStatus.REJECTED
            recommendation = f"Signature similarity too low ({max_similarity:.2f}). Reject the update request."
            requires_manual_review = False

        else:
            # Between manual_review_threshold and acceptance_threshold
            status = VerificationStatus.MANUAL_REVIEW
            recommendation = f"Similarity score ({max_similarity:.2f}) is borderline. Manual review recommended."
            requires_manual_review = True

        logger.info(
            f"Verification decision: {status.value} | "
            f"Confidence: {confidence:.4f} | "
            f"Max similarity: {max_similarity:.4f}"
        )

        return VerificationResult(
            status=status,
            confidence_score=confidence,
            max_similarity=max_similarity,
            avg_similarity=avg_similarity,
            recommendation=recommendation,
            all_similarities=similarities,
            requires_manual_review=requires_manual_review
        )

    def verify(
        self,
        model: SiameseModel,
        new_signature_embedding: torch.Tensor,
        reference_embeddings: List[torch.Tensor],
        timestamps: Optional[List[str]] = None
    ) -> VerificationResult:
        """
        Complete verification process

        Args:
            model: Siamese network model
            new_signature_embedding: Embedding of new signature
            reference_embeddings: List of reference signature embeddings
            timestamps: Optional timestamps for time decay

        Returns:
            VerificationResult object
        """
        # Limit to max reference signatures (use most recent if timestamps provided)
        if len(reference_embeddings) > self.max_reference_signatures:
            if timestamps:
                # Sort by timestamp and take most recent
                paired = list(zip(reference_embeddings, timestamps))
                paired.sort(key=lambda x: x[1] or '', reverse=True)
                reference_embeddings = [p[0] for p in paired[:self.max_reference_signatures]]
                timestamps = [p[1] for p in paired[:self.max_reference_signatures]]
            else:
                reference_embeddings = reference_embeddings[:self.max_reference_signatures]

        # Calculate similarities
        raw_similarities, weighted_similarities = self.calculate_similarities(
            model,
            new_signature_embedding,
            reference_embeddings,
            timestamps
        )

        # Make decision
        return self.make_decision(raw_similarities, weighted_similarities)

    def should_update_references(
        self,
        result: VerificationResult,
        current_reference_count: int,
        max_references: int = 5
    ) -> bool:
        """
        Determine if new signature should be added to reference pool
        Only for high-confidence accepted signatures
        """
        return (
            result.status == VerificationStatus.ACCEPTED and
            result.confidence_score >= 0.90 and
            current_reference_count < max_references
        )

