"""
DaGAM-Trans: Dual Graph Attention Module-based Transformer for Signature Forgery Detection

Proper implementation based on:
"DaGAM-Trans: Dual graph attention module-based transformer for offline
signature forgery detection" (2025)

ARCHITECTURE OVERVIEW (from paper):
1. Patch Embedding: Split image into non-overlapping patches (Section 3.2)
2. Positional Encoding: Add learnable position embeddings
3. Transformer Self-Attention: ViT-style attention layers (Section 3.2)
4. DaGAM Blocks: Dual graph attention modules
   - Spatial GAM: Graph attention on patch spatial relationships (Section 3.3.1)
   - Channel CAM: Graph attention on channel groups (Section 3.4)
5. GMSAPool: Graph Multi-Scale Adaptive Pooling (Section 3.3.2)
6. Classification Head: Binary output (genuine vs forged)

KEY INSIGHT: This is a SINGLE-IMAGE CLASSIFIER, NOT a Siamese network!
- Input: One signature image
- Output: Classification logits [forged_score, genuine_score]
- Training: Cross-entropy loss with genuine=1, forged=0 labels

Components implemented per paper equations:
- Graph Autoencoder (GAE): Section 3.3.1, Equations 5-9
- Graph Convolutional Network (GCN): Section 3.3.1, Equations 10-13
- Graph Attention Network (GAT): Section 3.4, Equations 21-24
- GMSAPool: Section 3.3.2, Algorithm 1, Equations 14-20
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, List
from pathlib import Path
from loguru import logger


# =============================================================================
# Graph Autoencoder (GAE) - Section 3.3.1, Equations 5-9
# =============================================================================

class GraphAutoencoder(nn.Module):
    """
    Graph Autoencoder for learning adjacency matrix from features.

    Paper Section 3.3.1:
    - Encodes node features to latent space
    - Reconstructs adjacency matrix via inner product decoder

    Equation 5: Z = GCN(X, A_init)
    Equation 6: A_hat = sigmoid(Z @ Z^T)
    """

    def __init__(self, in_features: int, hidden_dim: int = 64, latent_dim: int = 32):
        super().__init__()
        self.encoder_fc1 = nn.Linear(in_features, hidden_dim)
        self.encoder_fc2 = nn.Linear(hidden_dim, latent_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(latent_dim)

    def encode(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Encode features using initial adjacency matrix."""
        h = torch.bmm(adj, x) if adj.dim() == 3 else torch.matmul(adj, x)
        h = self.encoder_fc1(h)
        h = self.norm1(h)
        h = F.relu(h)

        z = torch.bmm(adj, h) if adj.dim() == 3 else torch.matmul(adj, h)
        z = self.encoder_fc2(z)
        z = self.norm2(z)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent representations to adjacency matrix (Eq. 6)."""
        adj_hat = torch.bmm(z, z.transpose(-2, -1))
        adj_hat = torch.sigmoid(adj_hat)
        return adj_hat

    def forward(self, x: torch.Tensor, adj_init: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Full forward pass."""
        z = self.encode(x, adj_init)
        adj_learned = self.decode(z)
        return adj_learned, z


# =============================================================================
# Graph Convolutional Network (GCN) Layer - Section 3.3.1, Equations 10-13
# =============================================================================

class GCNLayer(nn.Module):
    """
    Graph Convolutional Network layer.
    H^(l+1) = σ(D^(-1/2) @ A @ D^(-1/2) @ H^(l) @ W^(l))
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape

        # Add self-loops
        identity = torch.eye(N, device=x.device).unsqueeze(0).expand(B, -1, -1)
        adj_hat = adj + identity

        # Symmetric normalization
        degree = adj_hat.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        degree_inv_sqrt = torch.rsqrt(degree)
        adj_normalized = adj_hat * degree_inv_sqrt * degree_inv_sqrt.transpose(-2, -1)

        # Graph convolution
        support = torch.matmul(x, self.weight)
        output = torch.bmm(adj_normalized, support)

        if self.bias is not None:
            output = output + self.bias

        return output


class MultiLayerGCN(nn.Module):
    """Multi-layer GCN as described in the paper (Equations 12-13)."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        num_layers: int = 3,
        dropout: float = 0.1
    ):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        self.layers.append(GCNLayer(in_features, hidden_features))
        self.norms.append(nn.LayerNorm(hidden_features))

        for _ in range(num_layers - 2):
            self.layers.append(GCNLayer(hidden_features, hidden_features))
            self.norms.append(nn.LayerNorm(hidden_features))

        self.layers.append(GCNLayer(hidden_features, out_features))
        self.norms.append(nn.LayerNorm(out_features))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            x = layer(x, adj)
            x = norm(x)
            if i < self.num_layers - 1:
                x = F.gelu(x)
                x = self.dropout(x)
        return x


# =============================================================================
# Graph Attention Network (GAT) Layer - Section 3.4
# =============================================================================

class GATLayer(nn.Module):
    """
    Graph Attention Network layer for channel attention.
    Equations 21-24 from the paper.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        concat: bool = True,
        negative_slope: float = 0.2
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.concat = concat

        self.W = nn.Linear(in_features, out_features * num_heads, bias=False)
        self.a_l = nn.Parameter(torch.FloatTensor(num_heads, out_features))
        self.a_r = nn.Parameter(torch.FloatTensor(num_heads, out_features))

        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_l)
        nn.init.xavier_uniform_(self.a_r)

    def forward(self, x: torch.Tensor, adj: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, _ = x.shape

        h = self.W(x).view(B, N, self.num_heads, self.out_features)

        attn_l = (h * self.a_l).sum(dim=-1)
        attn_r = (h * self.a_r).sum(dim=-1)
        attn = attn_l.unsqueeze(2) + attn_r.unsqueeze(1)
        attn = self.leaky_relu(attn)

        if adj is not None:
            mask = (adj == 0).unsqueeze(-1)
            attn = attn.masked_fill(mask, float('-inf'))

        attn = F.softmax(attn, dim=2)
        attn = self.dropout(attn)

        h = h.permute(0, 2, 1, 3)
        attn = attn.permute(0, 3, 1, 2)
        out = torch.matmul(attn, h)
        out = out.permute(0, 2, 1, 3)

        if self.concat:
            out = out.reshape(B, N, -1)
        else:
            out = out.mean(dim=2)

        return out


# =============================================================================
# Spatial Graph Attention Module (GAM) - Section 3.3.1
# =============================================================================

class SpatialGAM(nn.Module):
    """
    Spatial Graph Attention Module.
    Captures spatial relationships between image patches using:
    1. k-NN adjacency construction
    2. Graph Autoencoder refinement
    3. Multi-layer GCN for graph-based attention
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        k_neighbors: int = 8,
        gcn_layers: int = 3,
        dropout: float = 0.1
    ):
        super().__init__()
        self.dim = dim
        self.k_neighbors = k_neighbors

        self.gae = GraphAutoencoder(
            in_features=dim,
            hidden_dim=dim // 2,
            latent_dim=dim // 4
        )
        self.gcn = MultiLayerGCN(
            in_features=dim,
            hidden_features=dim,
            out_features=dim,
            num_layers=gcn_layers,
            dropout=dropout
        )
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def _build_knn_adjacency(
        self,
        x: torch.Tensor,
        num_patches_h: int,
        num_patches_w: int
    ) -> torch.Tensor:
        """Build k-NN adjacency matrix based on spatial positions and features."""
        B, N, D = x.shape
        device = x.device

        positions = torch.stack(torch.meshgrid(
            torch.arange(num_patches_h, device=device),
            torch.arange(num_patches_w, device=device),
            indexing='ij'
        ), dim=-1).reshape(-1, 2).float()

        spatial_dist = torch.cdist(positions, positions)
        spatial_dist = spatial_dist.unsqueeze(0).expand(B, -1, -1)

        x_norm = F.normalize(x, p=2, dim=-1)
        feature_sim = torch.bmm(x_norm, x_norm.transpose(-2, -1))

        spatial_dist_norm = spatial_dist / (spatial_dist.max() + 1e-6)
        combined_score = feature_sim - 0.5 * spatial_dist_norm

        k = min(self.k_neighbors, N - 1)
        _, indices = combined_score.topk(k + 1, dim=-1)

        adj = torch.zeros(B, N, N, device=device)
        batch_indices = torch.arange(B, device=device).view(-1, 1, 1).expand(-1, N, k + 1)
        row_indices = torch.arange(N, device=device).view(1, -1, 1).expand(B, -1, k + 1)
        adj[batch_indices, row_indices, indices] = 1.0

        adj = (adj + adj.transpose(-2, -1)) / 2
        adj = (adj > 0).float()

        return adj

    def forward(self, x: torch.Tensor, num_patches_h: int, num_patches_w: int) -> torch.Tensor:
        B, N, D = x.shape

        cls_token = x[:, 0:1, :]
        patch_tokens = x[:, 1:, :]

        adj_init = self._build_knn_adjacency(patch_tokens, num_patches_h, num_patches_w)
        adj_learned, _ = self.gae(patch_tokens, adj_init)
        patch_out = self.gcn(patch_tokens, adj_learned)
        patch_out = self.proj(patch_out)
        patch_out = self.norm(patch_out)

        out = torch.cat([cls_token, patch_out], dim=1)
        return out


# =============================================================================
# Channel Graph Attention Module (CAM) - Section 3.4
# =============================================================================

class ChannelGAM(nn.Module):
    """
    Channel Graph Attention Module using GAT.
    Captures relationships between feature channels with explicit grouping.
    """

    def __init__(
        self,
        dim: int,
        num_groups: int = 8,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.dim = dim
        self.num_groups = num_groups
        self.group_dim = dim // num_groups

        assert dim % num_groups == 0

        self.group_proj = nn.Linear(dim, dim)
        self.affinity_proj = nn.Sequential(
            nn.Linear(self.group_dim, self.group_dim // 2),
            nn.ReLU(),
            nn.Linear(self.group_dim // 2, self.group_dim)
        )
        self.gat = GATLayer(
            in_features=self.group_dim,
            out_features=self.group_dim,
            num_heads=num_heads,
            dropout=dropout,
            concat=False
        )
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def _build_channel_adjacency(self, x: torch.Tensor) -> torch.Tensor:
        BN, G, D = x.shape
        x_affinity = self.affinity_proj(x)
        x_norm = F.normalize(x_affinity, p=2, dim=-1)
        affinity = torch.bmm(x_norm, x_norm.transpose(-2, -1))

        k = max(2, G // 2)
        topk_vals, _ = affinity.topk(k, dim=-1)
        threshold = topk_vals[:, :, -1].unsqueeze(-1)
        adj = (affinity >= threshold).float()

        identity = torch.eye(G, device=adj.device).unsqueeze(0).expand(BN, -1, -1)
        adj = torch.maximum(adj, identity)

        return adj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape

        x_grouped = self.group_proj(x)
        x_grouped = x_grouped.view(B, N, self.num_groups, self.group_dim)
        x_flat = x_grouped.view(B * N, self.num_groups, self.group_dim)

        adj = self._build_channel_adjacency(x_flat)
        out = self.gat(x_flat, adj)
        out = out.view(B, N, D)

        out = self.proj(out)
        out = self.norm(out)

        return out


# =============================================================================
# GMSAPool - Graph Multi-Scale Adaptive Pooling (Section 3.3.2)
# =============================================================================

class GMSAPool(nn.Module):
    """
    Graph Multi-Scale Adaptive Pooling.
    Extracts and aggregates multi-scale features using learned attention.
    """

    def __init__(self, dim: int, scales: List[int] = [1, 2, 4, 8], dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.scales = scales
        self.num_scales = len(scales)

        self.scale_projs = nn.ModuleList([nn.Linear(dim, dim) for _ in scales])
        self.scale_attention = nn.Sequential(
            nn.Linear(dim * self.num_scales, dim),
            nn.GELU(),
            nn.Linear(dim, self.num_scales),
            nn.Softmax(dim=-1)
        )
        self.scale_gcn = GCNLayer(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def _adaptive_pool(self, x: torch.Tensor, scale: int, H: int, W: int) -> torch.Tensor:
        B, N, D = x.shape

        if scale == 1:
            return x

        if scale * scale >= N:
            return x.mean(dim=1, keepdim=True)

        x_2d = x.view(B, H, W, D).permute(0, 3, 1, 2)
        pool_size = scale
        pooled = F.adaptive_avg_pool2d(x_2d, (max(1, H // pool_size), max(1, W // pool_size)))
        pooled = pooled.permute(0, 2, 3, 1).view(B, -1, D)

        return pooled

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B = x.shape[0]

        cls_token = x[:, 0, :]
        patches = x[:, 1:, :]

        scale_features = []
        for i, scale in enumerate(self.scales):
            pooled = self._adaptive_pool(patches, scale, H, W)
            pooled = pooled.mean(dim=1)
            pooled = self.scale_projs[i](pooled)
            scale_features.append(pooled)

        scale_stack = torch.stack(scale_features, dim=1)
        scale_adj = torch.ones(B, self.num_scales, self.num_scales, device=x.device)
        scale_stack = self.scale_gcn(scale_stack, scale_adj)

        concat_features = torch.cat(scale_features, dim=-1)
        attn_weights = self.scale_attention(concat_features)
        out = (scale_stack * attn_weights.unsqueeze(-1)).sum(dim=1)

        out = out + cls_token
        out = self.out_proj(out)
        out = self.norm(out)
        out = self.dropout(out)

        return out


# =============================================================================
# DaGAM Block - Combines Spatial and Channel Graph Attention
# =============================================================================

class DaGAMBlock(nn.Module):
    """
    Dual Graph Attention Module Block.
    Combines Spatial GAM + Channel CAM + Feed-forward MLP.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        k_neighbors: int = 8,
        num_groups: int = 8,
        gcn_layers: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim)
        self.spatial_gam = SpatialGAM(
            dim=dim,
            num_heads=num_heads,
            k_neighbors=k_neighbors,
            gcn_layers=gcn_layers,
            dropout=dropout
        )

        self.norm2 = nn.LayerNorm(dim)
        self.channel_gam = ChannelGAM(
            dim=dim,
            num_groups=num_groups,
            num_heads=num_heads // 2,
            dropout=dropout
        )

        self.norm3 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout)
        )

        self.drop_path = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, num_patches_h: int, num_patches_w: int) -> torch.Tensor:
        x = x + self.drop_path(self.spatial_gam(self.norm1(x), num_patches_h, num_patches_w))
        x = x + self.drop_path(self.channel_gam(self.norm2(x)))
        x = x + self.drop_path(self.mlp(self.norm3(x)))
        return x


# =============================================================================
# Transformer Self-Attention (Section 3.2)
# =============================================================================

class TransformerSelfAttention(nn.Module):
    """Standard Transformer Multi-Head Self-Attention."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape

        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, D)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class TransformerEncoderBlock(nn.Module):
    """Standard Transformer Encoder Block with Self-Attention + MLP."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        dropout: float = 0.1,
        attn_drop: float = 0.0
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim)
        self.attn = TransformerSelfAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=dropout
        )

        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout)
        )

        self.drop_path = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


# =============================================================================
# Patch Embedding (Section 3.2)
# =============================================================================

class PatchEmbedding(nn.Module):
    """
    Patch Embedding - splits image into non-overlapping patches.
    Image → Patches → Linear Projection
    """

    def __init__(self, in_channels: int = 1, patch_size: int = 16, embed_dim: int = 384):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        B, C, H, W = x.shape

        pad_h = (self.patch_size - H % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - W % self.patch_size) % self.patch_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')

        H_new, W_new = x.shape[2], x.shape[3]
        num_patches_h = H_new // self.patch_size
        num_patches_w = W_new // self.patch_size

        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)

        return x, num_patches_h, num_patches_w


# =============================================================================
# DaGAM-Trans Encoder
# =============================================================================

class DaGAMEncoder(nn.Module):
    """
    DaGAM-Trans Encoder (Section 3.2-3.4).

    Architecture:
    1. Patch Embedding
    2. CLS token + Positional Embedding
    3. Transformer Self-Attention Layers
    4. DaGAM Blocks (Spatial GAM + Channel CAM)
    5. GMSAPool for global representation
    """

    def __init__(
        self,
        in_channels: int = 1,
        patch_size: int = 16,
        embed_dim: int = 384,
        depth: int = 6,
        num_heads: int = 6,
        k_neighbors: int = 8,
        num_groups: int = 6,
        gcn_layers: int = 2,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        transformer_depth: int = 2
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size

        self.patch_embed = PatchEmbedding(in_channels, patch_size, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 197, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        # Transformer Self-Attention
        self.transformer_blocks = nn.ModuleList([
            TransformerEncoderBlock(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout
            )
            for _ in range(transformer_depth)
        ])

        # DaGAM Blocks
        self.dagam_blocks = nn.ModuleList([
            DaGAMBlock(
                dim=embed_dim, num_heads=num_heads, k_neighbors=k_neighbors,
                num_groups=num_groups, gcn_layers=gcn_layers,
                mlp_ratio=mlp_ratio, dropout=dropout
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.gmsa_pool = GMSAPool(dim=embed_dim, scales=[1, 2, 4], dropout=dropout)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def interpolate_pos_embed(self, x: torch.Tensor, num_patches: int) -> torch.Tensor:
        N = self.pos_embed.shape[1] - 1

        if num_patches == N:
            return self.pos_embed

        cls_pos = self.pos_embed[:, 0:1]
        patch_pos = self.pos_embed[:, 1:]

        dim = self.embed_dim
        h = w = int(N ** 0.5)
        new_h = new_w = int(num_patches ** 0.5)

        patch_pos = patch_pos.reshape(1, h, w, dim).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos, size=(new_h, new_w), mode='bicubic', align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, -1, dim)

        return torch.cat([cls_pos, patch_pos], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]

        x, num_patches_h, num_patches_w = self.patch_embed(x)
        num_patches = x.shape[1]

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        pos_embed = self.interpolate_pos_embed(x, num_patches)
        if pos_embed.shape[1] != x.shape[1]:
            pos_embed = torch.zeros(1, x.shape[1], self.embed_dim, device=x.device)
            nn.init.trunc_normal_(pos_embed, std=0.02)
        x = self.pos_drop(x + pos_embed)

        for transformer_block in self.transformer_blocks:
            x = transformer_block(x)

        for dagam_block in self.dagam_blocks:
            x = dagam_block(x, num_patches_h, num_patches_w)

        x = self.norm(x)
        global_feat = self.gmsa_pool(x, num_patches_h, num_patches_w)

        return global_feat


# =============================================================================
# DaGAM-Trans Classifier (Paper's Intended Architecture)
# =============================================================================

class DaGAMClassifier(nn.Module):
    """
    DaGAM-Trans Single-Image Classifier (Paper's Architecture).

    Binary classification: genuine (1) vs forged (0).

    THIS IS THE CORRECT APPROACH PER THE PAPER:
    - Input: SINGLE signature image
    - Output: Classification logits [forged_score, genuine_score]
    - Training: Cross-entropy loss

    For multi-reference verification in API, use verify() method which:
    1. Classifies the test signature
    2. Classifies reference signatures
    3. Makes decision based on combined classification
    """

    def __init__(
        self,
        embed_dim: int = 384,
        depth: int = 6,
        num_heads: int = 6,
        num_classes: int = 2,
        dropout: float = 0.3,
        model_size: str = "base"
    ):
        super().__init__()

        configs = {
            "small": {
                "embed_dim": 256, "depth": 4, "num_heads": 4,
                "k_neighbors": 6, "num_groups": 4, "gcn_layers": 2,
                "transformer_depth": 2
            },
            "base": {
                "embed_dim": 384, "depth": 6, "num_heads": 6,
                "k_neighbors": 8, "num_groups": 6, "gcn_layers": 2,
                "transformer_depth": 3
            },
            "large": {
                "embed_dim": 512, "depth": 8, "num_heads": 8,
                "k_neighbors": 12, "num_groups": 8, "gcn_layers": 3,
                "transformer_depth": 4
            },
        }

        if model_size in configs:
            cfg = configs[model_size]
            embed_dim = cfg["embed_dim"]
            depth = cfg["depth"]
            num_heads = cfg["num_heads"]
            k_neighbors = cfg["k_neighbors"]
            num_groups = cfg["num_groups"]
            gcn_layers = cfg["gcn_layers"]
            transformer_depth = cfg["transformer_depth"]
        else:
            k_neighbors = 8
            num_groups = embed_dim // 64
            gcn_layers = 2
            transformer_depth = 2

        self.embed_dim = embed_dim
        self.model_size = model_size
        self.num_classes = num_classes

        self.encoder = DaGAMEncoder(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            k_neighbors=k_neighbors,
            num_groups=num_groups,
            gcn_layers=gcn_layers,
            dropout=dropout,
            transformer_depth=transformer_depth
        )

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for single-image classification.

        Args:
            x: Input signature image (B, 1, H, W)

        Returns:
            logits: Classification logits (B, num_classes)
                    logits[:, 0] = forged score
                    logits[:, 1] = genuine score
        """
        features = self.encoder(x)
        features = self.norm(features)
        logits = self.head(features)
        return logits

    def predict(self, signature: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict if signature is genuine or forged.

        Returns:
            predictions: 0 = forged, 1 = genuine
            probabilities: probability of being genuine
        """
        logits = self.forward(signature)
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
        """
        Verify a test signature against references (for API serving).

        This method enables multi-reference verification while using single-image
        classification:
        1. Classify test signature → get genuine probability
        2. Classify each reference → get genuine probability
        3. If both are classified as genuine → accept

        Args:
            test_signature: Test signature (1, 1, H, W)
            reference_signatures: List of reference signatures
            threshold: Threshold for genuine classification

        Returns:
            Tuple of (is_genuine, confidence)
        """
        self.eval()
        with torch.no_grad():
            _, test_prob = self.predict(test_signature)
            test_prob_value = test_prob.item()

            ref_probs = []
            for ref in reference_signatures:
                _, ref_prob = self.predict(ref)
                ref_probs.append(ref_prob.item())

            avg_ref_prob = np.mean(ref_probs) if ref_probs else 0.0

            is_genuine = (test_prob_value > threshold) and (avg_ref_prob > threshold)
            confidence = min(test_prob_value, avg_ref_prob)

            return is_genuine, confidence


# =============================================================================
# Model Loading Function
# =============================================================================

def load_dagam_classifier(
    weights_path: Optional[str] = None,
    model_size: str = "base",
    num_classes: int = 2,
    device: Optional[torch.device] = None
) -> DaGAMClassifier:
    """
    Load DaGAM classifier (paper's intended architecture).

    Args:
        weights_path: Path to model weights
        model_size: Model size ("small", "base", "large")
        num_classes: Number of output classes (2 for binary)
        device: Device to load model on

    Returns:
        Loaded DaGAMClassifier model
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = DaGAMClassifier(model_size=model_size, num_classes=num_classes)

    if weights_path:
        weights_file = Path(weights_path)
        if weights_file.exists():
            logger.info(f"Loading DaGAM classifier from: {weights_path}")
            checkpoint = torch.load(weights_file, map_location=device, weights_only=False)

            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)

            logger.info("✓ DaGAM classifier weights loaded successfully")
        else:
            logger.warning(f"Weights file not found: {weights_path}")

    return model.to(device)

