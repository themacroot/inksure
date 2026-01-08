"""
Siamese Neural Network for Signature Verification
REDIRECT: This file imports from the canonical implementation to avoid code duplication.

For the actual implementation, see: models/siamese_model.py
"""

import torch
import torch.nn.functional as F
from typing import List, Dict
import numpy as np

# Import all classes and functions from the canonical implementation
from models.siamese_model import (
    CNNEncoder,
    SiameseNetwork,
    ContrastiveLoss,
    load_model,
    create_pretrained_model
)


class SignatureVerifier:
    """
    Wrapper class for signature verification operations
    Provides high-level API for signature verification tasks
    """

    def __init__(self, model_path: str = None, embedding_dim: int = 128):
        """
        Initialize the signature verifier

        Args:
            model_path: Path to pre-trained model weights
            embedding_dim: Dimension of embedding vectors
        """
        self.model = load_model(model_path=model_path, embedding_dim=embedding_dim)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)
        self.model.eval()

    def verify_signature(
        self,
        new_signature: torch.Tensor,
        reference_signatures: List[torch.Tensor],
        timestamps: List[str] = None
    ) -> Dict[str, any]:
        """
        Verify a signature against reference signatures

        Args:
            new_signature: Tensor of the new signature to verify
            reference_signatures: List of reference signature tensors
            timestamps: Optional list of timestamps for reference signatures

        Returns:
            Dictionary containing similarity scores and metrics
        """
        with torch.no_grad():
            # Get embedding for new signature
            if len(new_signature.shape) == 3:
                new_signature = new_signature.unsqueeze(0)  # Add batch dimension
            new_signature = new_signature.to(self.device)
            new_embedding = self.model.get_embedding(new_signature)

            # Compare with each reference signature
            similarities = []
            for ref_sig in reference_signatures:
                if len(ref_sig.shape) == 3:
                    ref_sig = ref_sig.unsqueeze(0)
                ref_sig = ref_sig.to(self.device)
                ref_embedding = self.model.get_embedding(ref_sig)

                # Calculate cosine similarity
                similarity = F.cosine_similarity(new_embedding, ref_embedding, dim=1)
                similarities.append(similarity.item())

            # Calculate aggregate metrics
            similarities_array = np.array(similarities)

            return {
                'max_similarity': float(similarities_array.max()),
                'avg_similarity': float(similarities_array.mean()),
                'min_similarity': float(similarities_array.min()),
                'std_similarity': float(similarities_array.std()),
                'all_scores': similarities,
                'reference_count': len(reference_signatures)
            }

    def compare_pair(
        self,
        signature1: torch.Tensor,
        signature2: torch.Tensor
    ) -> Dict[str, float]:
        """
        Compare two signatures directly

        Args:
            signature1: First signature tensor
            signature2: Second signature tensor

        Returns:
            Dictionary with similarity metrics
        """
        with torch.no_grad():
            if len(signature1.shape) == 3:
                signature1 = signature1.unsqueeze(0)
            if len(signature2.shape) == 3:
                signature2 = signature2.unsqueeze(0)

            signature1 = signature1.to(self.device)
            signature2 = signature2.to(self.device)

            emb1, emb2, distance = self.model(signature1, signature2)

            cosine_sim = F.cosine_similarity(emb1, emb2, dim=1)

            return {
                'cosine_similarity': cosine_sim.item(),
                'euclidean_distance': distance.item(),
                'is_similar': cosine_sim.item() > 0.85  # Default threshold
            }


# Re-export for backward compatibility
__all__ = [
    'CNNEncoder',
    'SiameseNetwork',
    'ContrastiveLoss',
    'load_model',
    'create_pretrained_model',
    'SignatureVerifier'
]

