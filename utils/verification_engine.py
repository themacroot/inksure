"""
Signature Verification Engine
Handles multi-reference comparison with time decay and adaptive thresholds
"""
import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass


@dataclass
class VerificationResult:
    """Result of signature verification"""
    status: str  # 'accepted', 'rejected', 'manual_review'
    confidence_score: float
    max_similarity: float
    avg_similarity: float
    recommendation: str
    all_similarities: List[float]
    requires_manual_review: bool
    timestamp: str


class VerificationEngine:
    """
    Advanced verification engine with multiple reference comparison
    and adaptive thresholding
    """
    def __init__(
        self,
        similarity_threshold: float = 0.85,
        manual_review_threshold: float = 0.70,
        max_reference_signatures: int = 5,
        time_decay_factor: float = 0.95
    ):
        """
        Args:
            similarity_threshold: Accept if similarity >= this value
            manual_review_threshold: Manual review if between this and similarity_threshold
            max_reference_signatures: Maximum reference signatures to compare
            time_decay_factor: Weight decay factor for older signatures (per month)
        """
        self.similarity_threshold = similarity_threshold
        self.manual_review_threshold = manual_review_threshold
        self.max_reference_signatures = max_reference_signatures
        self.time_decay_factor = time_decay_factor

    def calculate_age_weight(self, timestamp: Optional[str] = None) -> float:
        """
        Calculate weight based on signature age
        More recent signatures get higher weight

        Args:
            timestamp: ISO format timestamp of signature

        Returns:
            Weight factor (0-1)
        """
        if timestamp is None:
            return 1.0

        try:
            sig_date = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
            current_date = datetime.now()

            # Calculate months difference
            months_diff = (current_date.year - sig_date.year) * 12 + \
                         (current_date.month - sig_date.month)

            # Apply exponential decay
            weight = self.time_decay_factor ** months_diff

            return max(0.5, weight)  # Minimum weight of 0.5
        except:
            return 1.0

    def calculate_similarities(
        self,
        model,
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

    def make_decision(
        self,
        similarities: List[float],
        weighted_similarities: List[float]
    ) -> VerificationResult:
        """
        Make verification decision based on similarity scores

        Args:
            similarities: Raw similarity scores
            weighted_similarities: Time-weighted similarity scores

        Returns:
            VerificationResult object
        """
        max_similarity = max(weighted_similarities)
        avg_similarity = np.mean(weighted_similarities)

        # Determine status
        if max_similarity >= self.similarity_threshold:
            status = "accepted"
            recommendation = "Signature verified successfully. Matches reference signatures."
            requires_manual_review = False
        elif max_similarity >= self.manual_review_threshold:
            status = "manual_review"
            recommendation = f"Similarity score ({max_similarity:.2f}) is borderline. Manual review recommended."
            requires_manual_review = True
        else:
            status = "rejected"
            recommendation = f"Signature does not match reference. Potential forgery detected."
            requires_manual_review = False

        # Confidence score (normalized)
        confidence_score = min(max_similarity / self.similarity_threshold, 1.0)

        return VerificationResult(
            status=status,
            confidence_score=float(confidence_score),
            max_similarity=float(max_similarity),
            avg_similarity=float(avg_similarity),
            recommendation=recommendation,
            all_similarities=[float(s) for s in similarities],
            requires_manual_review=requires_manual_review,
            timestamp=datetime.now().isoformat()
        )

    def verify(
        self,
        model,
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
        # Limit to max reference signatures (use most recent)
        if len(reference_embeddings) > self.max_reference_signatures:
            if timestamps:
                # Sort by timestamp and take most recent
                paired = list(zip(reference_embeddings, timestamps))
                paired.sort(key=lambda x: x[1], reverse=True)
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
        result = self.make_decision(raw_similarities, weighted_similarities)

        return result

    def should_add_to_reference(
        self,
        result: VerificationResult,
        current_reference_count: int
    ) -> bool:
        """
        Determine if verified signature should be added to reference pool

        Args:
            result: Verification result
            current_reference_count: Current number of reference signatures

        Returns:
            True if should add to reference pool
        """
        # Only add if accepted with high confidence
        if result.status == "accepted" and result.confidence_score >= 0.90:
            # Add if we don't have enough references
            if current_reference_count < self.max_reference_signatures:
                return True
            # Replace oldest if we have maximum
            return True

        return False

