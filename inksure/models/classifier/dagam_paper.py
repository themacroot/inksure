"""
DaGAM-Trans: Paper-faithful Implementation

Based on: "DaGAM-Trans: Dual graph attention module-based transformer for
          offline signature forgery detection"

This is a cleaner, simpler implementation that closely follows the paper.
Key differences from the complex version:
- Simpler graph normalization
- k-NN based on feature distance only
- CLS token separated during DaGAM processing
- No GMSAPool (uses CLS token directly)
- No positional embeddings (implicit in patch positions)

Single-image classifier: genuine (1) vs forged (0)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List
from pathlib import Path
from loguru import logger
import numpy as np


def normalize_adj(adj: torch.Tensor) -> torch.Tensor:
    """
    Symmetric normalization of adjacency matrix.
    D^(-1/2) @ (A + I) @ D^(-1/2)
    """
    B, N, _ = adj.shape
    I = torch.eye(N, device=adj.device).unsqueeze(0)
    adj = adj + I  # Add self-loops
    deg = adj.sum(dim=-1)
    deg_inv_sqrt = (deg + 1e-6).pow(-0.5)
    D = torch.diag_embed(deg_inv_sqrt)
    return D @ adj @ D


class GCNLayer(nn.Module):
    """Simple Graph Convolutional Layer."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        adj_norm = normalize_adj(adj)
        return self.fc(adj_norm @ x)


class GraphAutoencoder(nn.Module):
    """
    Graph Autoencoder (Section 3.3.1).
    Learns adjacency matrix from node features.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.gcn1 = GCNLayer(dim, dim // 2)
        self.gcn2 = GCNLayer(dim // 2, dim // 4)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        z = F.relu(self.gcn1(x, adj))
        z = self.gcn2(z, adj)
        # Inner product decoder
        adj_hat = torch.sigmoid(z @ z.transpose(-1, -2))
        return adj_hat


class SpatialGAM(nn.Module):
    """
    Spatial Graph Attention Module (Section 3.3.1).
    Captures spatial relationships between patches using graph attention.
    """

    def __init__(self, dim: int, k: int = 8):
        super().__init__()
        self.k = k
        self.gae = GraphAutoencoder(dim)
        self.W = nn.Linear(dim, dim)
        self.attn = nn.Parameter(torch.empty(2 * dim))
        nn.init.xavier_uniform_(self.attn.unsqueeze(0))

    def build_knn(self, x: torch.Tensor) -> torch.Tensor:
        """Build k-NN adjacency based on feature distance."""
        B, N, _ = x.shape
        dist = torch.cdist(x, x)
        _, idx = dist.topk(min(self.k + 1, N), largest=False)
        adj = torch.zeros(B, N, N, device=x.device)
        adj.scatter_(2, idx, 1.0)
        return adj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Build initial k-NN graph
        adj0 = self.build_knn(x)
        # Refine with GAE
        adj = self.gae(x, adj0)

        # Graph attention
        h = self.W(x)
        B, N, D = h.shape

        hi = h.unsqueeze(2).expand(-1, -1, N, -1)
        hj = h.unsqueeze(1).expand(-1, N, -1, -1)

        # Attention coefficients
        e = torch.cat([hi, hj], dim=-1) @ self.attn
        e = F.leaky_relu(e, negative_slope=0.2)
        e = e.masked_fill(adj == 0, float("-inf"))

        alpha = F.softmax(e, dim=-1)
        # Handle NaN from all-inf rows
        alpha = torch.nan_to_num(alpha, nan=0.0)

        return alpha @ h


class ChannelGAT(nn.Module):
    """
    Channel Graph Attention Module (Section 3.4).
    Captures relationships between channel groups.
    """

    def __init__(self, dim: int, groups: int = 6):
        super().__init__()
        self.groups = groups
        self.group_dim = dim // groups
        self.W = nn.Linear(self.group_dim, self.group_dim)
        self.a = nn.Parameter(torch.empty(2 * self.group_dim))
        nn.init.xavier_uniform_(self.a.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        x = x.view(B, N, self.groups, self.group_dim)
        outs = []

        for i in range(N):
            h = self.W(x[:, i])  # (B, groups, group_dim)
            G = h.size(1)

            hi = h.unsqueeze(2).expand(-1, -1, G, -1)
            hj = h.unsqueeze(1).expand(-1, G, -1, -1)

            e = torch.cat([hi, hj], dim=-1) @ self.a
            e = F.leaky_relu(e, negative_slope=0.2)
            alpha = F.softmax(e, dim=-1)
            out = alpha @ h
            outs.append(out.reshape(B, -1))

        return torch.stack(outs, dim=1)


class DaGAMBlock(nn.Module):
    """
    DaGAM Block: Spatial GAM + Channel GAT + MLP.
    Key: CLS token is separated during processing.
    """

    def __init__(self, dim: int, groups: int = 6, k: int = 8, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.spatial = SpatialGAM(dim, k=k)
        self.norm2 = nn.LayerNorm(dim)
        self.channel = ChannelGAT(dim, groups=groups)
        self.norm3 = nn.LayerNorm(dim)

        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Separate CLS token from patch tokens
        cls, p = x[:, :1], x[:, 1:]

        # Spatial attention on patches only
        p = p + self.spatial(self.norm1(p))
        # Channel attention on patches only
        p = p + self.channel(self.norm2(p))
        # MLP
        p = p + self.mlp(self.norm3(p))

        return torch.cat([cls, p], dim=1)


class PatchEmbedding(nn.Module):
    """Split image into non-overlapping patches."""

    def __init__(self, in_channels: int = 1, patch_size: int = 16, dim: int = 384):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pad if needed
        B, C, H, W = x.shape
        pad_h = (self.patch_size - H % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - W % self.patch_size) % self.patch_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='constant', value=1.0)

        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)  # (B, N, D)
        x = self.norm(x)
        return x


class DaGAMEncoder(nn.Module):
    """
    DaGAM-Trans Encoder.
    Patch Embedding → CLS token → DaGAM Blocks → Output CLS
    """

    def __init__(
        self,
        depth: int = 6,
        dim: int = 384,
        groups: int = 6,
        k: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        self.patch = PatchEmbedding(dim=dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([
            DaGAMBlock(dim, groups=groups, k=k, dropout=dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)

        # Patch embedding
        x = self.patch(x)

        # Prepend CLS token
        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)

        # DaGAM blocks
        for blk in self.blocks:
            x = blk(x)

        # Return normalized CLS token
        return self.norm(x[:, 0])


class DaGAMTransPaper(nn.Module):
    """
    DaGAM-Trans Classifier (Paper's Architecture).

    Single-image binary classification:
    - Input: Signature image (B, 1, H, W)
    - Output: Logits (B, 2) for [forged, genuine]

    Training: CrossEntropyLoss with labels 0=forged, 1=genuine
    """

    def __init__(
        self,
        num_classes: int = 2,
        depth: int = 6,
        dim: int = 384,
        groups: int = 6,
        k: int = 8,
        dropout: float = 0.1,
        model_size: str = "base"
    ):
        super().__init__()

        # Model size configurations
        configs = {
            "small": {"depth": 4, "dim": 256, "groups": 4, "k": 6},
            "base": {"depth": 6, "dim": 384, "groups": 6, "k": 8},
            "large": {"depth": 8, "dim": 512, "groups": 8, "k": 12},
        }

        if model_size in configs:
            cfg = configs[model_size]
            depth = cfg["depth"]
            dim = cfg["dim"]
            groups = cfg["groups"]
            k = cfg["k"]

        self.model_size = model_size
        self.dim = dim

        self.encoder = DaGAMEncoder(
            depth=depth,
            dim=dim,
            groups=groups,
            k=k,
            dropout=dropout
        )
        self.head = nn.Linear(dim, num_classes)

        # Initialize head
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning logits."""
        feat = self.encoder(x)
        return self.head(feat)

    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict class and probability.

        Returns:
            predictions: 0=forged, 1=genuine
            genuine_prob: Probability of being genuine
        """
        logits = self.forward(x)
        probs = F.softmax(logits, dim=-1)
        predictions = torch.argmax(logits, dim=-1)
        genuine_prob = probs[:, 1]
        return predictions, genuine_prob

    def verify(
        self,
        test_signature: torch.Tensor,
        reference_signatures: List[torch.Tensor],
        threshold: float = 0.5
    ) -> Tuple[bool, float]:
        """Verify signature against references."""
        self.eval()
        with torch.no_grad():
            _, test_prob = self.predict(test_signature)
            test_prob_val = test_prob.item()

            ref_probs = []
            for ref in reference_signatures:
                _, ref_prob = self.predict(ref)
                ref_probs.append(ref_prob.item())

            avg_ref_prob = np.mean(ref_probs) if ref_probs else 0.0
            is_genuine = (test_prob_val > threshold) and (avg_ref_prob > threshold)
            confidence = min(test_prob_val, avg_ref_prob)

            return is_genuine, confidence


def load_dagam_paper(
    weights_path: Optional[str] = None,
    model_size: str = "base",
    device: Optional[torch.device] = None
) -> DaGAMTransPaper:
    """
    Load paper-faithful DaGAM-Trans model.

    Args:
        weights_path: Path to saved weights
        model_size: "small", "base", or "large"
        device: Device to load to

    Returns:
        Loaded model in eval mode
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = DaGAMTransPaper(model_size=model_size)

    if weights_path and Path(weights_path).exists():
        logger.info(f"Loading DaGAM-Trans (paper) from: {weights_path}")
        checkpoint = torch.load(weights_path, map_location=device, weights_only=False)

        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        logger.info("✓ Weights loaded successfully")

    model = model.to(device)
    model.eval()
    return model


def build_training_components(model_size: str = "base", lr: float = 3e-4):
    """
    Build model with training components as per paper.

    Returns:
        model, optimizer, scheduler, loss_fn
    """
    model = DaGAMTransPaper(model_size=model_size)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=300
    )

    loss_fn = nn.CrossEntropyLoss()

    return model, optimizer, scheduler, loss_fn

