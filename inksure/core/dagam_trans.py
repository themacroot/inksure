"""
DaGAM-Trans: Dual Graph Attention Module-based Transformer for Signature Forgery Detection

Proper implementation based on:
"DaGAM-Trans: Dual graph attention module-based transformer for offline
signature forgery detection" (2025)

This implementation includes:
1. Graph Autoencoder (GAE) for adjacency matrix construction (Section 3.3.1, Eq. 5-9)
2. Graph Convolutional Network (GCN) for spatial graph attention (Section 3.3.1, Eq. 10-13)
3. Graph Attention Network (GAT) based channel attention (Section 3.4, Eq. 21-24)
4. GMSAPool - Graph Multi-Scale Adaptive Pooling (Section 3.3.2, Algorithm 1, Eq. 14-20)
5. DaGAM Block combining spatial and channel graph attention
6. Binary classification head (genuine vs forged)

Architecture Overview:
- Input: Grayscale signature image (preprocessed)
- Patch Embedding: Split into non-overlapping patches
- DaGAM Encoder: Stack of DaGAM blocks with graph-based attention
- Classification Head: Binary output (genuine/forged)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import Tuple, Optional, List, Union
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
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        # Encoder: Two-layer GCN
        self.encoder_fc1 = nn.Linear(in_features, hidden_dim)
        self.encoder_fc2 = nn.Linear(hidden_dim, latent_dim)

        # Layer norms for stability
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(latent_dim)

    def encode(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Encode features using initial adjacency matrix.

        Args:
            x: Node features (B, N, D)
            adj: Initial adjacency matrix (B, N, N) or (N, N)

        Returns:
            z: Latent representations (B, N, latent_dim)
        """
        # First GCN layer: h = ReLU(A @ X @ W1)
        h = torch.bmm(adj, x) if adj.dim() == 3 else torch.matmul(adj, x)
        h = self.encoder_fc1(h)
        h = self.norm1(h)
        h = F.relu(h)

        # Second GCN layer: z = A @ h @ W2
        z = torch.bmm(adj, h) if adj.dim() == 3 else torch.matmul(adj, h)
        z = self.encoder_fc2(z)
        z = self.norm2(z)

        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent representations to adjacency matrix.

        Equation 6: A_hat = sigmoid(Z @ Z^T)

        Args:
            z: Latent representations (B, N, latent_dim)

        Returns:
            adj_hat: Reconstructed adjacency matrix (B, N, N)
        """
        # Inner product decoder
        adj_hat = torch.bmm(z, z.transpose(-2, -1))
        adj_hat = torch.sigmoid(adj_hat)
        return adj_hat

    def forward(self, x: torch.Tensor, adj_init: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full forward pass: encode then decode.

        Args:
            x: Node features (B, N, D)
            adj_init: Initial adjacency matrix

        Returns:
            adj_learned: Learned adjacency matrix (B, N, N)
            z: Latent representations (B, N, latent_dim)
        """
        z = self.encode(x, adj_init)
        adj_learned = self.decode(z)
        return adj_learned, z


# =============================================================================
# Graph Convolutional Network (GCN) Layer - Section 3.3.1, Equations 10-13
# =============================================================================

class GCNLayer(nn.Module):
    """
    Graph Convolutional Network layer.

    Paper Equation 10-11:
    H^(l+1) = σ(D^(-1/2) @ A @ D^(-1/2) @ H^(l) @ W^(l))

    Where:
    - A: Adjacency matrix (with self-loops)
    - D: Degree matrix
    - H: Node features
    - W: Learnable weight matrix
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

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
        """
        Forward pass.

        Args:
            x: Node features (B, N, in_features)
            adj: Adjacency matrix (B, N, N)

        Returns:
            Output features (B, N, out_features)
        """
        # Add self-loops: A_hat = A + I
        B, N, _ = x.shape
        identity = torch.eye(N, device=x.device).unsqueeze(0).expand(B, -1, -1)
        adj_hat = adj + identity

        # Compute degree matrix D and its inverse square root
        # D_ii = sum_j A_ij
        degree = adj_hat.sum(dim=-1, keepdim=True)  # (B, N, 1)
        degree = degree.clamp(min=1e-6)  # Avoid division by zero
        degree_inv_sqrt = torch.rsqrt(degree)  # D^(-1/2)

        # Symmetric normalization: D^(-1/2) @ A @ D^(-1/2)
        adj_normalized = adj_hat * degree_inv_sqrt * degree_inv_sqrt.transpose(-2, -1)

        # Graph convolution: H' = A_norm @ H @ W
        support = torch.matmul(x, self.weight)  # (B, N, out_features)
        output = torch.bmm(adj_normalized, support)  # (B, N, out_features)

        if self.bias is not None:
            output = output + self.bias

        return output


class MultiLayerGCN(nn.Module):
    """
    Multi-layer GCN as described in the paper (Equations 12-13).

    Iteratively applies GCN layers to refine spatial features.
    """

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

        # First layer
        self.layers.append(GCNLayer(in_features, hidden_features))
        self.norms.append(nn.LayerNorm(hidden_features))

        # Hidden layers
        for _ in range(num_layers - 2):
            self.layers.append(GCNLayer(hidden_features, hidden_features))
            self.norms.append(nn.LayerNorm(hidden_features))

        # Output layer
        self.layers.append(GCNLayer(hidden_features, out_features))
        self.norms.append(nn.LayerNorm(out_features))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through all GCN layers.

        Args:
            x: Node features (B, N, in_features)
            adj: Adjacency matrix (B, N, N)

        Returns:
            Output features (B, N, out_features)
        """
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            x = layer(x, adj)
            x = norm(x)
            if i < self.num_layers - 1:  # No activation after last layer
                x = F.gelu(x)
                x = self.dropout(x)
        return x


# =============================================================================
# Graph Attention Network (GAT) Layer - For Channel Attention (Section 3.4)
# =============================================================================

class GATLayer(nn.Module):
    """
    Graph Attention Network layer for channel attention.

    Paper Section 3.4, Equations 21-24:
    - Computes attention coefficients between channel groups
    - Uses learnable attention mechanism

    Equation 21: e_ij = LeakyReLU(a^T [W*h_i || W*h_j])
    Equation 22: α_ij = softmax_j(e_ij)
    Equation 23: h'_i = σ(Σ_j α_ij * W * h_j)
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
        self.negative_slope = negative_slope

        # Linear transformation for each head
        self.W = nn.Linear(in_features, out_features * num_heads, bias=False)

        # Attention mechanism: a = [a_l || a_r] where a_l, a_r ∈ R^out_features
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
        """
        Forward pass.

        Args:
            x: Node features (B, N, in_features)
            adj: Optional adjacency matrix for masking (B, N, N)

        Returns:
            Output features (B, N, out_features * num_heads) if concat
                           (B, N, out_features) if not concat
        """
        B, N, _ = x.shape

        # Linear transformation: (B, N, out_features * num_heads)
        h = self.W(x)
        h = h.view(B, N, self.num_heads, self.out_features)  # (B, N, H, F)

        # Compute attention scores
        # e_ij = a_l^T * h_i + a_r^T * h_j
        attn_l = (h * self.a_l).sum(dim=-1)  # (B, N, H)
        attn_r = (h * self.a_r).sum(dim=-1)  # (B, N, H)

        # Broadcasting: e_ij = attn_l_i + attn_r_j
        attn = attn_l.unsqueeze(2) + attn_r.unsqueeze(1)  # (B, N, N, H)
        attn = self.leaky_relu(attn)

        # Mask attention if adjacency provided
        if adj is not None:
            mask = (adj == 0).unsqueeze(-1)  # (B, N, N, 1)
            attn = attn.masked_fill(mask, float('-inf'))

        # Softmax normalization
        attn = F.softmax(attn, dim=2)  # (B, N, N, H)
        attn = self.dropout(attn)

        # Aggregate: h'_i = Σ_j α_ij * h_j
        h = h.permute(0, 2, 1, 3)  # (B, H, N, F)
        attn = attn.permute(0, 3, 1, 2)  # (B, H, N, N)
        out = torch.matmul(attn, h)  # (B, H, N, F)
        out = out.permute(0, 2, 1, 3)  # (B, N, H, F)

        if self.concat:
            out = out.reshape(B, N, -1)  # (B, N, H * F)
        else:
            out = out.mean(dim=2)  # (B, N, F)

        return out


# =============================================================================
# Spatial Graph Attention Module (GAM) - Section 3.3.1
# =============================================================================

class SpatialGAM(nn.Module):
    """
    Spatial Graph Attention Module.

    Paper Section 3.3.1:
    1. Construct initial adjacency from spatial positions (k-NN)
    2. Learn refined adjacency using Graph Autoencoder
    3. Apply multi-layer GCN for graph-based spatial attention

    This captures spatial relationships between image patches.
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

        # Graph Autoencoder for learning adjacency
        self.gae = GraphAutoencoder(
            in_features=dim,
            hidden_dim=dim // 2,
            latent_dim=dim // 4
        )

        # Multi-layer GCN
        self.gcn = MultiLayerGCN(
            in_features=dim,
            hidden_features=dim,
            out_features=dim,
            num_layers=gcn_layers,
            dropout=dropout
        )

        # Output projection
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def _build_knn_adjacency(
        self,
        x: torch.Tensor,
        num_patches_h: int,
        num_patches_w: int
    ) -> torch.Tensor:
        """
        Build k-NN adjacency matrix based on spatial positions.

        Uses both feature similarity and spatial proximity.

        Args:
            x: Patch features (B, N, D) - excluding CLS token
            num_patches_h: Number of patches in height
            num_patches_w: Number of patches in width

        Returns:
            adj: Adjacency matrix (B, N, N)
        """
        B, N, D = x.shape
        device = x.device

        # Create spatial position indices
        positions = torch.stack(torch.meshgrid(
            torch.arange(num_patches_h, device=device),
            torch.arange(num_patches_w, device=device),
            indexing='ij'
        ), dim=-1).reshape(-1, 2).float()  # (N, 2)

        # Compute spatial distances
        spatial_dist = torch.cdist(positions, positions)  # (N, N)
        spatial_dist = spatial_dist.unsqueeze(0).expand(B, -1, -1)  # (B, N, N)

        # Compute feature similarity
        x_norm = F.normalize(x, p=2, dim=-1)
        feature_sim = torch.bmm(x_norm, x_norm.transpose(-2, -1))  # (B, N, N)

        # Combined score: high similarity + low spatial distance
        # Normalize spatial distance to [0, 1]
        spatial_dist_norm = spatial_dist / (spatial_dist.max() + 1e-6)
        combined_score = feature_sim - 0.5 * spatial_dist_norm

        # K-NN: keep top-k neighbors
        k = min(self.k_neighbors, N - 1)
        _, indices = combined_score.topk(k + 1, dim=-1)  # +1 to include self

        # Create adjacency matrix
        adj = torch.zeros(B, N, N, device=device)
        batch_indices = torch.arange(B, device=device).view(-1, 1, 1).expand(-1, N, k + 1)
        row_indices = torch.arange(N, device=device).view(1, -1, 1).expand(B, -1, k + 1)
        adj[batch_indices, row_indices, indices] = 1.0

        # Make symmetric
        adj = (adj + adj.transpose(-2, -1)) / 2
        adj = (adj > 0).float()

        return adj

    def forward(
        self,
        x: torch.Tensor,
        num_patches_h: int,
        num_patches_w: int
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input features (B, N, D) including CLS token at position 0
            num_patches_h: Number of patches in height
            num_patches_w: Number of patches in width

        Returns:
            Output features (B, N, D)
        """
        B, N, D = x.shape

        # Separate CLS token
        cls_token = x[:, 0:1, :]  # (B, 1, D)
        patch_tokens = x[:, 1:, :]  # (B, N-1, D)

        # Build initial k-NN adjacency
        adj_init = self._build_knn_adjacency(patch_tokens, num_patches_h, num_patches_w)

        # Learn refined adjacency using Graph Autoencoder
        adj_learned, _ = self.gae(patch_tokens, adj_init)

        # Apply multi-layer GCN
        patch_out = self.gcn(patch_tokens, adj_learned)

        # Project output
        patch_out = self.proj(patch_out)
        patch_out = self.norm(patch_out)

        # Concatenate CLS token back
        out = torch.cat([cls_token, patch_out], dim=1)

        return out


# =============================================================================
# Channel Graph Attention Module (CAM) - Section 3.4
# =============================================================================

class ChannelGAM(nn.Module):
    """
    Channel Graph Attention Module using GAT.

    Paper Section 3.4, Equations 21-24:
    1. Explicit channel grouping (Eq. 21)
    2. Build channel affinity matrix (Eq. 22-23)
    3. Apply GAT for channel attention (Eq. 24)

    This captures relationships between feature channels with explicit grouping.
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

        assert dim % num_groups == 0, f"dim {dim} must be divisible by num_groups {num_groups}"

        # Explicit channel grouping projection (Paper Eq. 21)
        self.group_proj = nn.Linear(dim, dim)

        # Affinity matrix construction (Paper Eq. 22-23)
        self.affinity_proj = nn.Sequential(
            nn.Linear(self.group_dim, self.group_dim // 2),
            nn.ReLU(),
            nn.Linear(self.group_dim // 2, self.group_dim)
        )

        # GAT layer for channel attention (Paper Eq. 24)
        self.gat = GATLayer(
            in_features=self.group_dim,
            out_features=self.group_dim,
            num_heads=num_heads,
            dropout=dropout,
            concat=False  # Average heads
        )

        # Output projection
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def _build_channel_adjacency(self, x: torch.Tensor) -> torch.Tensor:
        """
        Build channel adjacency with explicit affinity matrix construction.

        Paper Equations 22-23: Build affinity matrix between channel groups

        Args:
            x: Group features (B * N, G, group_dim)

        Returns:
            adj: Adjacency matrix (B * N, G, G)
        """
        BN, G, D = x.shape

        # Apply affinity projection for better feature representation
        x_affinity = self.affinity_proj(x)  # (B*N, G, group_dim)

        # Normalize for stable correlation computation
        x_norm = F.normalize(x_affinity, p=2, dim=-1)

        # Compute affinity matrix (Paper Eq. 22-23)
        affinity = torch.bmm(x_norm, x_norm.transpose(-2, -1))  # (B*N, G, G)

        # Apply learnable threshold for adjacency
        # Use top-k instead of fixed threshold for more adaptive behavior
        k = max(2, G // 2)  # Keep at least top 50% connections

        # Get top-k values for each row
        topk_vals, _ = affinity.topk(k, dim=-1)
        threshold = topk_vals[:, :, -1].unsqueeze(-1)  # (B*N, G, 1)

        # Create adjacency matrix
        adj = (affinity >= threshold).float()

        # Ensure self-loops
        identity = torch.eye(G, device=adj.device).unsqueeze(0).expand(BN, -1, -1)
        adj = torch.maximum(adj, identity)

        return adj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with explicit channel grouping.

        Args:
            x: Input features (B, N, D)

        Returns:
            Output features (B, N, D)
        """
        B, N, D = x.shape

        # Step 1: Explicit channel grouping (Paper Eq. 21)
        x_grouped = self.group_proj(x)  # Project before grouping
        x_grouped = x_grouped.view(B, N, self.num_groups, self.group_dim)

        # Flatten batch and sequence: (B * N, G, group_dim)
        x_flat = x_grouped.view(B * N, self.num_groups, self.group_dim)

        # Step 2: Build channel affinity matrix (Paper Eq. 22-23)
        adj = self._build_channel_adjacency(x_flat)

        # Step 3: Apply GAT for channel attention (Paper Eq. 24)
        out = self.gat(x_flat, adj)  # (B * N, G, group_dim)

        # Reshape back: (B, N, D)
        out = out.view(B, N, D)

        # Project and normalize
        out = self.proj(out)
        out = self.norm(out)

        return out


# =============================================================================
# GMSAPool - Graph Multi-Scale Adaptive Pooling (Section 3.3.2, Algorithm 1)
# =============================================================================

class GMSAPool(nn.Module):
    """
    Graph Multi-Scale Adaptive Pooling.

    Paper Section 3.3.2, Algorithm 1, Equations 14-20:
    1. Extract multi-scale features using different pooling sizes
    2. Build graph between scales
    3. Aggregate using learned attention weights

    This captures global context at multiple granularities.
    """

    def __init__(
        self,
        dim: int,
        scales: List[int] = [1, 2, 4, 8],
        dropout: float = 0.1
    ):
        super().__init__()
        self.dim = dim
        self.scales = scales
        self.num_scales = len(scales)

        # Projection for each scale
        self.scale_projs = nn.ModuleList([
            nn.Linear(dim, dim) for _ in scales
        ])

        # Learnable scale attention weights
        self.scale_attention = nn.Sequential(
            nn.Linear(dim * self.num_scales, dim),
            nn.GELU(),
            nn.Linear(dim, self.num_scales),
            nn.Softmax(dim=-1)
        )

        # GCN for scale graph
        self.scale_gcn = GCNLayer(dim, dim)

        # Output projection
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def _adaptive_pool(self, x: torch.Tensor, scale: int, H: int, W: int) -> torch.Tensor:
        """
        Adaptive pooling at given scale.

        Args:
            x: Patch features (B, N, D) excluding CLS
            scale: Pooling scale (number of patches to pool)
            H: Number of patches in height
            W: Number of patches in width

        Returns:
            Pooled features (B, N//scale^2 or 1, D)
        """
        B, N, D = x.shape

        if scale == 1:
            return x

        # Global average pooling for large scales
        if scale * scale >= N:
            return x.mean(dim=1, keepdim=True)  # (B, 1, D)

        # Reshape and pool
        x_2d = x.view(B, H, W, D).permute(0, 3, 1, 2)  # (B, D, H, W)

        pool_size = scale
        pooled = F.adaptive_avg_pool2d(x_2d, (max(1, H // pool_size), max(1, W // pool_size)))
        pooled = pooled.permute(0, 2, 3, 1).view(B, -1, D)  # (B, N', D)

        return pooled

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input features (B, N, D) including CLS token
            H: Number of patches in height
            W: Number of patches in width

        Returns:
            Pooled global feature (B, D)
        """
        B = x.shape[0]

        # Separate CLS and patches
        cls_token = x[:, 0, :]  # (B, D)
        patches = x[:, 1:, :]  # (B, N-1, D)

        # Extract multi-scale features
        scale_features = []
        for i, scale in enumerate(self.scales):
            pooled = self._adaptive_pool(patches, scale, H, W)  # (B, N', D)
            pooled = pooled.mean(dim=1)  # (B, D) - global average
            pooled = self.scale_projs[i](pooled)  # (B, D)
            scale_features.append(pooled)

        # Stack scale features: (B, num_scales, D)
        scale_stack = torch.stack(scale_features, dim=1)

        # Build scale adjacency (fully connected for simplicity)
        scale_adj = torch.ones(B, self.num_scales, self.num_scales, device=x.device)

        # Apply GCN on scale graph
        scale_stack = self.scale_gcn(scale_stack, scale_adj)

        # Compute attention weights
        concat_features = torch.cat(scale_features, dim=-1)  # (B, D * num_scales)
        attn_weights = self.scale_attention(concat_features)  # (B, num_scales)

        # Weighted aggregation
        out = (scale_stack * attn_weights.unsqueeze(-1)).sum(dim=1)  # (B, D)

        # Combine with CLS token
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

    Combines:
    1. Spatial Graph Attention (GAM) - for patch relationships
    2. Channel Graph Attention (CAM) - for feature channel relationships
    3. Feed-forward MLP

    Uses pre-norm residual connections.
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

        # Spatial Graph Attention
        self.norm1 = nn.LayerNorm(dim)
        self.spatial_gam = SpatialGAM(
            dim=dim,
            num_heads=num_heads,
            k_neighbors=k_neighbors,
            gcn_layers=gcn_layers,
            dropout=dropout
        )

        # Channel Graph Attention
        self.norm2 = nn.LayerNorm(dim)
        self.channel_gam = ChannelGAM(
            dim=dim,
            num_groups=num_groups,
            num_heads=num_heads // 2,
            dropout=dropout
        )

        # Feed-forward MLP
        self.norm3 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout)
        )

        # Dropout for residual
        self.drop_path = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        num_patches_h: int,
        num_patches_w: int
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input features (B, N, D)
            num_patches_h: Number of patches in height
            num_patches_w: Number of patches in width

        Returns:
            Output features (B, N, D)
        """
        # Spatial Graph Attention with residual
        x = x + self.drop_path(self.spatial_gam(self.norm1(x), num_patches_h, num_patches_w))

        # Channel Graph Attention with residual
        x = x + self.drop_path(self.channel_gam(self.norm2(x)))

        # MLP with residual
        x = x + self.drop_path(self.mlp(self.norm3(x)))

        return x


# =============================================================================
# Transformer Self-Attention Layer (Section 3.2 - CRITICAL for paper accuracy)
# =============================================================================

class TransformerSelfAttention(nn.Module):
    """
    Standard Transformer Multi-Head Self-Attention.

    Paper Section 3.2 requires ViT-style self-attention BEFORE graph processing.
    This captures global relationships between all patches.

    Flow: Patch Tokens → Self-Attention → Output Tokens
    """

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

        assert dim % num_heads == 0, f"dim {dim} must be divisible by num_heads {num_heads}"

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tokens (B, N, D)
        Returns:
            Output tokens (B, N, D)
        """
        B, N, D = x.shape

        # Compute Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, N, head_dim)
        q, k, v = qkv.unbind(0)  # Each: (B, H, N, head_dim)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, N, N)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, D)  # (B, N, D)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class TransformerEncoderBlock(nn.Module):
    """
    Standard Transformer Encoder Block with Self-Attention + MLP.

    Paper Section 3.2: ViT-style transformer block.
    Uses Pre-LN (LayerNorm before attention/MLP) for stability.
    """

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

        # Self-Attention
        self.norm1 = nn.LayerNorm(dim)
        self.attn = TransformerSelfAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=dropout
        )

        # MLP
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout)
        )

        # Drop path for stochastic depth (optional)
        self.drop_path = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tokens (B, N, D)
        Returns:
            Output tokens (B, N, D)
        """
        # Self-Attention with residual
        x = x + self.drop_path(self.attn(self.norm1(x)))

        # MLP with residual
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


# =============================================================================
# Patch Embedding (Section 3.2 - ViT Tokenization)
# =============================================================================

class PatchEmbedding(nn.Module):
    """
    Patch Embedding layer - splits image into non-overlapping patches.

    Paper Section 3.2: Image → Patches → Linear Projection
    Uses conv2d with kernel_size=stride=patch_size for efficient patchification.
    """

    def __init__(
        self,
        in_channels: int = 1,
        patch_size: int = 16,
        embed_dim: int = 384
    ):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        """
        Forward pass.

        Args:
            x: Input image (B, C, H, W)

        Returns:
            patches: Patch embeddings (B, N, embed_dim)
            num_patches_h: Number of patches in height
            num_patches_w: Number of patches in width
        """
        B, C, H, W = x.shape

        # Pad if necessary
        pad_h = (self.patch_size - H % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - W % self.patch_size) % self.patch_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')

        H_new, W_new = x.shape[2], x.shape[3]
        num_patches_h = H_new // self.patch_size
        num_patches_w = W_new // self.patch_size

        # Patchify
        x = self.proj(x)  # (B, embed_dim, H', W')
        x = x.flatten(2).transpose(1, 2)  # (B, N, embed_dim)
        x = self.norm(x)

        return x, num_patches_h, num_patches_w


# =============================================================================
# DaGAM-Trans Encoder
# =============================================================================

class DaGAMEncoder(nn.Module):
    """
    DaGAM-Trans Encoder.

    Full encoder architecture (Section 3.2):
    1. Patch Embedding (Image → Patches → Linear Projection)
    2. CLS token + Positional Embedding
    3. Transformer Self-Attention Layers (CRITICAL - Section 3.2)
    4. Stack of DaGAM Blocks (Spatial GAM + Channel CAM)
    5. GMSAPool for global representation

    The paper requires ViT-style self-attention BEFORE graph processing!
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
        transformer_depth: int = 2  # Number of transformer layers before DaGAM
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size

        # Patch Embedding (Section 3.2)
        self.patch_embed = PatchEmbedding(in_channels, patch_size, embed_dim)

        # CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Positional embedding (learnable)
        # Default for 14x14 patches + 1 CLS = 197
        self.pos_embed = nn.Parameter(torch.zeros(1, 197, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        # =====================================================================
        # Transformer Self-Attention Layers (Section 3.2 - CRITICAL!)
        # Paper requires ViT-style self-attention before graph processing
        # =====================================================================
        self.transformer_blocks = nn.ModuleList([
            TransformerEncoderBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout
            )
            for _ in range(transformer_depth)
        ])

        # =====================================================================
        # DaGAM Blocks (Section 3.3 - Spatial GAM + Channel CAM)
        # Applied AFTER transformer self-attention
        # =====================================================================
        self.dagam_blocks = nn.ModuleList([
            DaGAMBlock(
                dim=embed_dim,
                num_heads=num_heads,
                k_neighbors=k_neighbors,
                num_groups=num_groups,
                gcn_layers=gcn_layers,
                mlp_ratio=mlp_ratio,
                dropout=dropout
            )
            for _ in range(depth)
        ])

        # Final normalization
        self.norm = nn.LayerNorm(embed_dim)

        # GMSAPool for global representation (Section 3.3.2)
        self.gmsa_pool = GMSAPool(dim=embed_dim, scales=[1, 2, 4], dropout=dropout)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def interpolate_pos_embed(self, x: torch.Tensor, num_patches: int) -> torch.Tensor:
        """
        Interpolate positional embeddings for different sequence lengths.
        """
        N = self.pos_embed.shape[1] - 1  # Exclude CLS token

        if num_patches == N:
            return self.pos_embed

        cls_pos = self.pos_embed[:, 0:1]
        patch_pos = self.pos_embed[:, 1:]

        # Interpolate patch positions
        dim = self.embed_dim
        h = w = int(N ** 0.5)
        new_h = new_w = int(num_patches ** 0.5)

        patch_pos = patch_pos.reshape(1, h, w, dim).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos, size=(new_h, new_w), mode='bicubic', align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, -1, dim)

        return torch.cat([cls_pos, patch_pos], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input image (B, 1, H, W)

        Returns:
            Global feature vector (B, embed_dim)
        """
        B = x.shape[0]

        # Step 1: Patch embedding (Section 3.2)
        x, num_patches_h, num_patches_w = self.patch_embed(x)
        num_patches = x.shape[1]

        # Step 2: Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        # Step 3: Add positional embedding (Section 3.2)
        pos_embed = self.interpolate_pos_embed(x, num_patches)
        if pos_embed.shape[1] != x.shape[1]:
            # Fallback: create new positional embedding
            pos_embed = torch.zeros(1, x.shape[1], self.embed_dim, device=x.device)
            nn.init.trunc_normal_(pos_embed, std=0.02)
        x = self.pos_drop(x + pos_embed)

        # Step 4: Transformer Self-Attention (Section 3.2 - CRITICAL!)
        # This captures global relationships between ALL patches
        for transformer_block in self.transformer_blocks:
            x = transformer_block(x)

        # Step 5: DaGAM blocks (Section 3.3 - Spatial GAM + Channel CAM)
        # Graph attention is applied AFTER transformer self-attention
        for dagam_block in self.dagam_blocks:
            x = dagam_block(x, num_patches_h, num_patches_w)

        x = self.norm(x)

        # Step 6: GMSAPool for global representation (Section 3.3.2)
        global_feat = self.gmsa_pool(x, num_patches_h, num_patches_w)

        return global_feat


# =============================================================================
# DaGAM-Trans Classifier (Paper's Intended Architecture)
# =============================================================================

class DaGAMClassifier(nn.Module):
    """
    DaGAM-Trans Single-Image Classifier (Paper's Architecture).

    Binary classification: genuine vs forged.

    Paper Architecture (Section 3.2-3.4):
    1. Patch Embedding: Image → Patches → Linear Projection
    2. Positional Encoding
    3. Transformer Self-Attention (Section 3.2 - ViT backbone)
    4. Spatial GAM (Section 3.3.1 - Graph attention on patch spatial relationships)
    5. Channel CAM (Section 3.4 - Graph attention on channel groups)
    6. GMSAPool (Section 3.3.2 - Multi-scale adaptive pooling)
    7. Classification Head

    The paper's approach:
    - Input: SINGLE signature image
    - Output: {genuine=1, forged=0}
    - Loss: Cross-entropy

    For API serving with multiple reference signatures, use the verify() method
    which compares against references by averaging predictions.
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

        # Model size configurations with transformer_depth
        configs = {
            "small": {
                "embed_dim": 256, "depth": 4, "num_heads": 4,
                "k_neighbors": 6, "num_groups": 4, "gcn_layers": 2,
                "transformer_depth": 2  # ViT self-attention layers
            },
            "base": {
                "embed_dim": 384, "depth": 6, "num_heads": 6,
                "k_neighbors": 8, "num_groups": 6, "gcn_layers": 2,
                "transformer_depth": 3  # ViT self-attention layers
            },
            "large": {
                "embed_dim": 512, "depth": 8, "num_heads": 8,
                "k_neighbors": 12, "num_groups": 8, "gcn_layers": 3,
                "transformer_depth": 4  # ViT self-attention layers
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

        # Single-image encoder (paper's approach)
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

        # =====================================================================
        # Classification Head (Paper's approach - single image to class)
        # =====================================================================

        # Feature normalization
        self.norm = nn.LayerNorm(embed_dim)

        # Classification head (genuine vs forged)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes)
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights following ViT/DeiT conventions."""
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for single-image classification (paper's approach).

        Args:
            x: Input signature image (B, 1, H, W)

        Returns:
            logits: Classification logits (B, num_classes)
                    - logits[:, 0] = forged score
                    - logits[:, 1] = genuine score
        """
        # Extract features using DaGAM encoder
        features = self.encoder(x)  # (B, embed_dim)

        # Normalize and classify
        features = self.norm(features)
        logits = self.head(features)  # (B, num_classes)

        return logits

    def predict(
        self,
        signature: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict if signature is genuine or forged.

        Args:
            signature: Input signature (B, 1, H, W)

        Returns:
            Tuple of (predictions, probabilities)
            predictions: 0 = forged, 1 = genuine
            probabilities: probability of being genuine
        """
        logits = self.forward(signature)
        probs = F.softmax(logits, dim=-1)
        predictions = torch.argmax(logits, dim=-1)
        genuine_prob = probs[:, 1]  # Probability of genuine class
        return predictions, genuine_prob

    def verify(
        self,
        test_signature: torch.Tensor,
        reference_signatures: List[torch.Tensor],
        threshold: float = 0.5
    ) -> Tuple[bool, float]:
        """
        Verify a test signature against multiple references (for API serving).

        This method enables multi-reference verification while using single-image
        classification. The approach:
        1. Classify test signature → get genuine probability
        2. Classify each reference → get genuine probability
        3. If test is classified as genuine AND references are genuine → accept
        4. Otherwise → reject

        Args:
            test_signature: Test signature (1, 1, H, W)
            reference_signatures: List of reference signatures
            threshold: Threshold for genuine classification (default: 0.5)

        Returns:
            Tuple of (is_genuine, confidence)
        """
        self.eval()
        with torch.no_grad():
            # Classify test signature
            _, test_prob = self.predict(test_signature)
            test_prob_value = test_prob.item()

            # Classify all reference signatures
            ref_probs = []
            for ref in reference_signatures:
                _, ref_prob = self.predict(ref)
                ref_probs.append(ref_prob.item())

            # Average reference probabilities
            avg_ref_prob = np.mean(ref_probs) if ref_probs else 0.0

            # Decision logic:
            # - Test must be classified as genuine (> threshold)
            # - References must be classified as genuine (avg > threshold)
            # - Final confidence is the minimum of the two
            is_genuine = (test_prob_value > threshold) and (avg_ref_prob > threshold)
            confidence = min(test_prob_value, avg_ref_prob)

            return is_genuine, confidence


# =============================================================================
# Siamese Wrapper (for backward compatibility)
# =============================================================================

class SiameseNetworkDaGAM(nn.Module):
    """
    Siamese wrapper for DaGAM encoder.

    NOTE: This is NOT the paper's intended architecture.
    Provided for backward compatibility with Siamese-based systems.

    For paper's approach, use DaGAMClassifier.
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        dropout: float = 0.3,
        model_size: str = "base",
        patch_size: int = 16
    ):
        super().__init__()

        configs = {
            "small": {"embed_dim": 256, "depth": 4, "num_heads": 4, "transformer_depth": 2},
            "base": {"embed_dim": 384, "depth": 6, "num_heads": 6, "transformer_depth": 3},
            "large": {"embed_dim": 512, "depth": 8, "num_heads": 8, "transformer_depth": 4},
        }

        if model_size not in configs:
            model_size = "base"

        cfg = configs[model_size]

        self.encoder = DaGAMEncoder(
            embed_dim=cfg["embed_dim"],
            depth=cfg["depth"],
            num_heads=cfg["num_heads"],
            dropout=dropout,
            transformer_depth=cfg["transformer_depth"]
        )

        # Project to final embedding dimension
        self.projection = nn.Sequential(
            nn.Linear(cfg["embed_dim"], embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim)
        )

        self.embedding_dim = embedding_dim
        self.model_size = model_size

    def forward_one(self, x: torch.Tensor) -> torch.Tensor:
        """Extract embedding from one signature."""
        feat = self.encoder(x)
        emb = self.projection(feat)
        emb = F.normalize(emb, p=2, dim=1)
        return emb

    def forward(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Siamese forward pass."""
        emb1 = self.forward_one(img1)
        emb2 = self.forward_one(img2)
        distance = F.pairwise_distance(emb1, emb2)
        return emb1, emb2, distance

    def get_embedding(self, img: torch.Tensor) -> torch.Tensor:
        """Get embedding for a single image."""
        self.eval()
        with torch.no_grad():
            if len(img.shape) == 3:
                img = img.unsqueeze(0)
            return self.forward_one(img)

    def calculate_similarity(
        self,
        emb1: torch.Tensor,
        emb2: torch.Tensor
    ) -> torch.Tensor:
        """Calculate cosine similarity."""
        return F.cosine_similarity(emb1, emb2, dim=1)


# =============================================================================
# Model Loading Functions
# =============================================================================

def load_dagam_classifier(
    weights_path: Optional[str] = None,
    model_size: str = "base",
    num_classes: int = 2,
    device: Optional[torch.device] = None
) -> DaGAMClassifier:
    """Load DaGAM classifier (paper's intended architecture)."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = DaGAMClassifier(model_size=model_size, num_classes=num_classes)

    if weights_path:
        from pathlib import Path
        if Path(weights_path).exists():
            checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            logger.info(f"Loaded DaGAM classifier from {weights_path}")

    return model.to(device)


def load_model_dagam(
    weights_path: Optional[str] = None,
    embedding_dim: int = 256,
    dropout: float = 0.3,
    model_size: str = "base",
    device: Optional[torch.device] = None
) -> SiameseNetworkDaGAM:
    """Load DaGAM Siamese wrapper (for backward compatibility)."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = SiameseNetworkDaGAM(
        embedding_dim=embedding_dim,
        dropout=dropout,
        model_size=model_size
    )

    if weights_path:
        from pathlib import Path
        if Path(weights_path).exists():
            checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            logger.info(f"Loaded DaGAM Siamese model from {weights_path}")

    return model.to(device)
