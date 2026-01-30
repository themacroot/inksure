"""
Enhanced Verification Engine with Forensic Features
Combines deep learning models with forensic heuristics for ultra-high security

This module provides:
1. Multi-model support (CNN, FCN, ConvNeXt)
2. Forensic feature augmentation for enhanced accuracy
3. Ensemble scoring for critical transactions
4. Detailed forgery analysis and reporting

Note: For DaGAM classification, use DaGAMClassifier directly.
DaGAM is a single-image classifier, not compatible with Siamese verification.
"""
import torch
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
from datetime import datetime
from dataclasses import dataclass, field
from loguru import logger

from .verification_engine import (
    VerificationEngine,
    VerificationResult,
    VerificationStatus
)
from .forensic_features import (
    ForensicFeatureExtractor,
    ForensicFeatures,
    ForensicValidator
)
# Import from new modular structure
from ..models.siamese import SiameseNetwork, SiameseNetworkFCN, SiameseNetworkConvNeXt


# Type alias for any supported Siamese model
SupportedModel = Union[SiameseNetwork, SiameseNetworkFCN, SiameseNetworkConvNeXt]


@dataclass
class EnhancedVerificationResult(VerificationResult):
    """Extended verification result with forensic analysis"""
    forensic_score: Optional[float] = None
    forensic_breakdown: Optional[Dict[str, float]] = None
    forgery_indicators: Optional[Dict[str, Tuple[bool, str]]] = None
    combined_score: Optional[float] = None
    model_type: str = "unknown"
    forensic_enabled: bool = False

    def to_dict(self) -> Dict:
        """Convert to dictionary with forensic details"""
        base = super().to_dict()
        base.update({
            'forensic_score': round(self.forensic_score, 4) if self.forensic_score else None,
            'forensic_breakdown': self.forensic_breakdown,
            'forgery_indicators': {
                k: {'detected': v[0], 'reason': v[1]}
                for k, v in (self.forgery_indicators or {}).items()
            },
            'combined_score': round(self.combined_score, 4) if self.combined_score else None,
            'model_type': self.model_type,
            'forensic_enabled': self.forensic_enabled
        })
        return base


class EnhancedVerificationEngine(VerificationEngine):
    """
    Enhanced verification engine combining deep learning with forensic analysis

    Recommended for high-value transaction verification where accuracy is critical.

    Features:
    - Supports all model architectures (CNN, FCN, ConvNeXt, DaGAM-Trans)
    - Forensic feature extraction for human-like analysis
    - Combined scoring with configurable weights
    - Detailed forgery indicator reporting

    Usage:
        engine = EnhancedVerificationEngine(
            forensic_enabled=True,
            forensic_weight=0.3
        )
        result = engine.verify_with_forensics(
            model=dagam_model,
            new_signature_image=test_img,
            new_signature_embedding=test_emb,
            reference_embeddings=ref_embs,
            reference_images=ref_imgs
        )
    """

    def __init__(
        self,
        acceptance_threshold: float = 0.85,
        rejection_threshold: float = 0.60,
        manual_review_threshold: float = 0.70,
        max_reference_signatures: int = 5,
        time_decay_factor: float = 0.95,
        min_confidence: float = 0.50,
        forensic_enabled: bool = True,
        forensic_weight: float = 0.3,
        curvature_threshold: float = 0.5,
        min_stroke_length: int = 20
    ):
        """
        Initialize enhanced verification engine

        Args:
            acceptance_threshold: Minimum similarity for automatic acceptance
            rejection_threshold: Maximum similarity for automatic rejection
            manual_review_threshold: Threshold for manual review
            max_reference_signatures: Maximum references to compare
            time_decay_factor: Weight decay per month for older signatures
            min_confidence: Minimum confidence for acceptance
            forensic_enabled: Enable forensic feature analysis
            forensic_weight: Weight for forensic score (0.0-1.0)
            curvature_threshold: Threshold for hesitation detection
            min_stroke_length: Minimum stroke length to analyze
        """
        super().__init__(
            acceptance_threshold=acceptance_threshold,
            rejection_threshold=rejection_threshold,
            manual_review_threshold=manual_review_threshold,
            max_reference_signatures=max_reference_signatures,
            time_decay_factor=time_decay_factor,
            min_confidence=min_confidence
        )

        self.forensic_enabled = forensic_enabled
        self.forensic_weight = forensic_weight
        self.model_weight = 1.0 - forensic_weight

        if forensic_enabled:
            self.forensic_extractor = ForensicFeatureExtractor(
                curvature_threshold=curvature_threshold,
                min_stroke_length=min_stroke_length
            )
            self.forensic_validator = ForensicValidator(self.forensic_extractor)
            logger.info(f"Forensic analysis enabled with weight {forensic_weight}")
        else:
            self.forensic_extractor = None
            self.forensic_validator = None

    def _get_model_type(self, model: SupportedModel) -> str:
        """Get the model type string"""
        if isinstance(model, SiameseNetworkDaGAM):
            return "dagam"
        elif isinstance(model, SiameseNetworkConvNeXt):
            return "convnext"
        elif isinstance(model, SiameseNetworkFCN):
            return "fcn"
        elif isinstance(model, SiameseNetwork):
            return "fixed"
        else:
            return "unknown"

    def extract_forensic_features(
        self,
        image: np.ndarray
    ) -> Optional[ForensicFeatures]:
        """
        Extract forensic features from a signature image

        Args:
            image: Signature image (numpy array)

        Returns:
            ForensicFeatures or None if disabled
        """
        if not self.forensic_enabled or self.forensic_extractor is None:
            return None

        return self.forensic_extractor.extract_features(image)

    def calculate_forensic_score(
        self,
        reference_features: List[ForensicFeatures],
        test_features: ForensicFeatures
    ) -> Tuple[float, Dict[str, float]]:
        """
        Calculate forensic similarity score

        Args:
            reference_features: List of reference signature features
            test_features: Test signature features

        Returns:
            Tuple of (score, breakdown)
        """
        if not reference_features:
            return 0.5, {}

        # Compare with all references, use best match
        best_score = 0.0
        best_breakdown = {}

        for ref_features in reference_features:
            score, breakdown = self.forensic_extractor.get_forensic_confidence(
                ref_features, test_features
            )
            if score > best_score:
                best_score = score
                best_breakdown = breakdown

        return best_score, best_breakdown

    def detect_forgery_indicators(
        self,
        test_features: ForensicFeatures
    ) -> Dict[str, Tuple[bool, str]]:
        """
        Detect forgery indicators in test signature

        Args:
            test_features: Features from test signature

        Returns:
            Dict of indicator name to (detected, reason)
        """
        if self.forensic_extractor is None:
            return {}

        return self.forensic_extractor.detect_forgery_indicators(test_features)

    def combine_scores(
        self,
        model_similarity: float,
        forensic_score: Optional[float]
    ) -> float:
        """
        Combine model similarity with forensic score

        Args:
            model_similarity: Similarity from deep learning model
            forensic_score: Score from forensic analysis

        Returns:
            Combined score
        """
        if forensic_score is None or not self.forensic_enabled:
            return model_similarity

        combined = (
            self.model_weight * model_similarity +
            self.forensic_weight * forensic_score
        )

        return float(np.clip(combined, 0, 1))

    def calculate_similarities(
        self,
        model: SupportedModel,
        new_signature_embedding: torch.Tensor,
        reference_embeddings: List[torch.Tensor],
        timestamps: Optional[List[str]] = None
    ) -> Tuple[List[float], List[float]]:
        """
        Calculate similarity scores with all reference signatures
        Works with any supported model type

        Args:
            model: Any supported Siamese network model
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
            # Calculate cosine similarity - works for all model types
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

    def verify_with_forensics(
        self,
        model: SupportedModel,
        new_signature_image: np.ndarray,
        new_signature_embedding: torch.Tensor,
        reference_embeddings: List[torch.Tensor],
        reference_images: Optional[List[np.ndarray]] = None,
        timestamps: Optional[List[str]] = None
    ) -> EnhancedVerificationResult:
        """
        Complete verification with forensic analysis

        Args:
            model: Any supported Siamese network model
            new_signature_image: Test signature image (numpy array)
            new_signature_embedding: Embedding of test signature
            reference_embeddings: List of reference embeddings
            reference_images: Optional list of reference images for forensic analysis
            timestamps: Optional timestamps for time decay

        Returns:
            EnhancedVerificationResult with full analysis
        """
        import time
        start_time = time.time()

        model_type = self._get_model_type(model)

        # Limit references
        if len(reference_embeddings) > self.max_reference_signatures:
            if timestamps:
                paired = list(zip(reference_embeddings, timestamps))
                if reference_images:
                    paired = [(e, t, i) for (e, t), i in zip(paired, reference_images)]
                    paired.sort(key=lambda x: x[1] or '', reverse=True)
                    reference_embeddings = [p[0] for p in paired[:self.max_reference_signatures]]
                    timestamps = [p[1] for p in paired[:self.max_reference_signatures]]
                    reference_images = [p[2] for p in paired[:self.max_reference_signatures]]
                else:
                    paired.sort(key=lambda x: x[1] or '', reverse=True)
                    reference_embeddings = [p[0] for p in paired[:self.max_reference_signatures]]
                    timestamps = [p[1] for p in paired[:self.max_reference_signatures]]
            else:
                reference_embeddings = reference_embeddings[:self.max_reference_signatures]
                if reference_images:
                    reference_images = reference_images[:self.max_reference_signatures]

        # Calculate model similarities
        raw_similarities, weighted_similarities = self.calculate_similarities(
            model, new_signature_embedding, reference_embeddings, timestamps
        )

        max_model_similarity = max(weighted_similarities) if weighted_similarities else 0.0

        # Forensic analysis
        forensic_score = None
        forensic_breakdown = None
        forgery_indicators = None

        if self.forensic_enabled and reference_images:
            try:
                # Extract test signature features
                test_features = self.forensic_extractor.extract_features(new_signature_image)

                # Extract reference features
                reference_features = [
                    self.forensic_extractor.extract_features(img)
                    for img in reference_images
                ]

                # Calculate forensic score
                forensic_score, forensic_breakdown = self.calculate_forensic_score(
                    reference_features, test_features
                )

                # Detect forgery indicators
                forgery_indicators = self.detect_forgery_indicators(test_features)

                logger.debug(f"Forensic score: {forensic_score:.4f}")

            except Exception as e:
                logger.warning(f"Forensic analysis failed: {e}")
                forensic_score = None

        # Combine scores
        combined_score = self.combine_scores(max_model_similarity, forensic_score)

        # Adjust decision based on forgery indicators
        forgery_penalty = 0.0
        if forgery_indicators:
            num_flags = sum(1 for detected, _ in forgery_indicators.values() if detected)
            forgery_penalty = num_flags * 0.03  # 3% penalty per flag

        final_score = max(0, combined_score - forgery_penalty)

        # Make decision using adjusted scores
        avg_similarity = float(np.mean(raw_similarities)) if raw_similarities else 0.0
        confidence = self._calculate_confidence(weighted_similarities, final_score)

        # Decision logic with combined score
        if final_score >= self.acceptance_threshold and confidence >= self.min_confidence:
            status = VerificationStatus.ACCEPTED
            recommendation = "Signature verified successfully. Matches reference signatures."
            requires_manual_review = False
        elif final_score < self.rejection_threshold:
            status = VerificationStatus.REJECTED
            recommendation = f"Signature does not match. Potential forgery (combined score: {final_score:.2f})."
            requires_manual_review = False
        elif final_score < self.manual_review_threshold:
            status = VerificationStatus.REJECTED
            recommendation = f"Signature similarity too low ({final_score:.2f}). Reject request."
            requires_manual_review = False
        else:
            status = VerificationStatus.MANUAL_REVIEW
            recommendation = f"Combined score ({final_score:.2f}) is borderline. Manual review recommended."
            requires_manual_review = True

        # Add forensic indicator warnings
        if forgery_indicators:
            flagged = [k for k, (detected, _) in forgery_indicators.items() if detected]
            if flagged:
                recommendation += f" Forensic flags: {', '.join(flagged)}."

        processing_time = (time.time() - start_time) * 1000

        logger.info(
            f"Enhanced verification: {status.value} | "
            f"Model: {max_model_similarity:.4f} | "
            f"Forensic: {forensic_score:.4f if forensic_score else 'N/A'} | "
            f"Combined: {final_score:.4f} | "
            f"Type: {model_type}"
        )

        return EnhancedVerificationResult(
            status=status,
            confidence_score=confidence,
            max_similarity=max_model_similarity,
            avg_similarity=avg_similarity,
            recommendation=recommendation,
            all_similarities=raw_similarities,
            requires_manual_review=requires_manual_review,
            processing_time_ms=processing_time,
            forensic_score=forensic_score,
            forensic_breakdown=forensic_breakdown,
            forgery_indicators=forgery_indicators,
            combined_score=final_score,
            model_type=model_type,
            forensic_enabled=self.forensic_enabled
        )

    def verify(
        self,
        model: SupportedModel,
        new_signature_embedding: torch.Tensor,
        reference_embeddings: List[torch.Tensor],
        timestamps: Optional[List[str]] = None
    ) -> VerificationResult:
        """
        Standard verification (without forensic analysis)
        Compatible with base VerificationEngine interface

        For forensic analysis, use verify_with_forensics() instead.
        """
        # Limit references
        if len(reference_embeddings) > self.max_reference_signatures:
            if timestamps:
                paired = list(zip(reference_embeddings, timestamps))
                paired.sort(key=lambda x: x[1] or '', reverse=True)
                reference_embeddings = [p[0] for p in paired[:self.max_reference_signatures]]
                timestamps = [p[1] for p in paired[:self.max_reference_signatures]]
            else:
                reference_embeddings = reference_embeddings[:self.max_reference_signatures]

        # Calculate similarities
        raw_similarities, weighted_similarities = self.calculate_similarities(
            model, new_signature_embedding, reference_embeddings, timestamps
        )

        # Make decision
        return self.make_decision(raw_similarities, weighted_similarities)


def load_model_by_type(
    model_type: str,
    weights_path: Optional[str] = None,
    embedding_dim: int = 256,
    dropout: float = 0.3,
    input_size: Tuple[int, int] = (155, 220),
    model_size: str = "base",
    device: Optional[torch.device] = None
) -> SupportedModel:
    """
    Load a model by type string

    Args:
        model_type: One of "fixed", "fcn", "convnext", "dagam"
        weights_path: Path to model weights
        embedding_dim: Embedding dimension
        dropout: Dropout rate
        input_size: Input size for fixed model
        model_size: Size for convnext/dagam ("tiny", "small", "base", "large")
        device: Device to load on

    Returns:
        Loaded model of appropriate type
    """
    from .siamese_network import load_model, load_model_fcn
    from .convnext_encoder import load_model_convnext
    from .dagam_trans import load_model_dagam

    if model_type == "dagam":
        return load_model_dagam(
            weights_path=weights_path,
            embedding_dim=embedding_dim,
            dropout=dropout,
            model_size=model_size,
            device=device
        )
    elif model_type == "convnext":
        return load_model_convnext(
            weights_path=weights_path,
            embedding_dim=embedding_dim,
            dropout=dropout,
            model_size=model_size,
            device=device
        )
    elif model_type == "fcn":
        return load_model_fcn(
            weights_path=weights_path,
            embedding_dim=embedding_dim,
            dropout=dropout,
            device=device
        )
    else:  # "fixed" or default
        return load_model(
            weights_path=weights_path,
            embedding_dim=embedding_dim,
            dropout=dropout,
            input_size=input_size,
            device=device
        )

