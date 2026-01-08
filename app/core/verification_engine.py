from typing import List, Dict, Tuple
from enum import Enum
import time
from loguru import logger


class VerificationStatus(str, Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    MANUAL_REVIEW = "manual_review"


class VerificationEngine:
    """Decision engine for signature verification"""

    def __init__(
        self,
        acceptance_threshold: float = 0.85,
        rejection_threshold: float = 0.60,
        min_confidence: float = 0.50
    ):
        self.acceptance_threshold = acceptance_threshold
        self.rejection_threshold = rejection_threshold
        self.min_confidence = min_confidence

    def make_decision(
        self,
        similarity_scores: Dict[str, float],
        reference_count: int
    ) -> Dict[str, any]:
        """
        Make verification decision based on similarity scores

        Args:
            similarity_scores: Dictionary with max, avg, and all scores
            reference_count: Number of reference signatures used

        Returns:
            Verification result with status and details
        """
        max_score = similarity_scores['max_similarity']
        avg_score = similarity_scores['avg_similarity']
        all_scores = similarity_scores['all_scores']

        # Calculate confidence based on consistency across references
        confidence = self._calculate_confidence(all_scores, max_score)

        # Decision logic
        if max_score >= self.acceptance_threshold and confidence >= self.min_confidence:
            status = VerificationStatus.ACCEPTED
            recommendation = "Signature verified successfully. Proceed with update."

        elif max_score < self.rejection_threshold:
            status = VerificationStatus.REJECTED
            recommendation = "Signature does not match. Reject the update request."

        else:
            # Between thresholds or low confidence
            status = VerificationStatus.MANUAL_REVIEW
            recommendation = "Signature requires manual review by authorized personnel."

        result = {
            'verification_status': status.value,
            'confidence_score': round(confidence, 4),
            'similarity_score': round(max_score, 4),
            'average_similarity': round(avg_score, 4),
            'recommendation': recommendation,
            'details': {
                'individual_scores': [round(s, 4) for s in all_scores],
                'reference_count': reference_count,
                'threshold_used': self.acceptance_threshold
            }
        }

        # Audit log
        logger.info(
            f"Verification decision: {status.value} | "
            f"Confidence: {confidence:.4f} | "
            f"Max similarity: {max_score:.4f}"
        )

        return result

    def _calculate_confidence(self, all_scores: List[float], max_score: float) -> float:
        """
        Calculate confidence based on score consistency
        Higher confidence if multiple references agree
        """
        if len(all_scores) == 1:
            return max_score

        # Calculate standard deviation
        import statistics
        std_dev = statistics.stdev(all_scores) if len(all_scores) > 1 else 0

        # Lower std_dev = higher confidence
        consistency_factor = 1.0 - min(std_dev, 0.3)

        # Combine max score with consistency
        confidence = max_score * (0.7 + 0.3 * consistency_factor)

        return min(confidence, 1.0)

    def should_update_references(
        self,
        status: str,
        confidence: float,
        current_reference_count: int,
        max_references: int = 5
    ) -> bool:
        """
        Determine if new signature should be added to reference pool
        Only for high-confidence accepted signatures
        """
        return (
            status == VerificationStatus.ACCEPTED.value and
            confidence >= 0.90 and
            current_reference_count < max_references
        )

    def get_audit_log(
        self,
        customer_id: str,
        result: Dict[str, any],
        request_metadata: Dict[str, any]
    ) -> Dict[str, any]:
        """Generate audit trail entry"""
        return {
            'timestamp': time.time(),
            'customer_id': customer_id,
            'verification_status': result['verification_status'],
            'confidence_score': result['confidence_score'],
            'similarity_score': result['similarity_score'],
            'metadata': request_metadata,
            'recommendation': result['recommendation']
        }

