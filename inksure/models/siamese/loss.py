"""
Contrastive Loss for Siamese Network Training

Based on: "Dimensionality Reduction by Learning an Invariant Mapping"
          (Hadsell et al., 2006)

The loss encourages:
- Similar pairs (same person): embeddings close together (small distance)
- Dissimilar pairs (different/forged): embeddings far apart (distance > margin)

Formula: L = y * d² + (1-y) * max(margin - d, 0)²

Where:
- y = 1 for similar pairs (genuine-genuine from same person)
- y = 0 for dissimilar pairs (genuine-forged or different persons)
- d = Euclidean distance between embeddings
- margin = threshold for dissimilar pairs (typically 1.0)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss for Siamese Network training

    This loss function trains the network to:
    1. Pull together embeddings from the same person (genuine pairs)
    2. Push apart embeddings from different persons/forgeries

    The margin parameter controls how far apart dissimilar pairs should be.
    SigNet paper uses margin=1.0
    """

    def __init__(self, margin: float = 1.0):
        """
        Initialize contrastive loss

        Args:
            margin: Margin for dissimilar pairs (default 1.0 per SigNet paper)
        """
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(
        self,
        embedding1: torch.Tensor,
        embedding2: torch.Tensor,
        label: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculate contrastive loss

        Args:
            embedding1: First signature embedding (batch, embedding_dim)
            embedding2: Second signature embedding (batch, embedding_dim)
            label: 1 for genuine pair (same person), 0 for dissimilar pair

        Returns:
            Loss tensor (scalar)
        """
        euclidean_distance = F.pairwise_distance(embedding1, embedding2)

        # Loss for similar pairs: minimize distance squared
        loss_similar = label * torch.pow(euclidean_distance, 2)

        # Loss for dissimilar pairs: push apart beyond margin
        loss_dissimilar = (1 - label) * torch.pow(
            torch.clamp(self.margin - euclidean_distance, min=0.0), 2
        )

        return torch.mean(loss_similar + loss_dissimilar)


class TripletLoss(nn.Module):
    """
    Triplet Loss - Alternative to Contrastive Loss

    Uses triplets of (anchor, positive, negative) instead of pairs.
    Can lead to better embedding quality but requires triplet mining.

    Formula: L = max(d(a, p) - d(a, n) + margin, 0)

    Where:
    - a = anchor signature
    - p = positive (same person as anchor)
    - n = negative (different person/forgery)
    """

    def __init__(self, margin: float = 1.0):
        """
        Initialize triplet loss

        Args:
            margin: Margin between positive and negative distances
        """
        super(TripletLoss, self).__init__()
        self.margin = margin

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculate triplet loss

        Args:
            anchor: Anchor embedding
            positive: Positive embedding (same person)
            negative: Negative embedding (different person)

        Returns:
            Loss tensor
        """
        pos_distance = F.pairwise_distance(anchor, positive)
        neg_distance = F.pairwise_distance(anchor, negative)

        loss = torch.clamp(pos_distance - neg_distance + self.margin, min=0.0)

        return torch.mean(loss)

