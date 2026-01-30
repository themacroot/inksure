"""
ConvNeXt Encoder for Signature Verification
Based on: A ConvNet for the 2020s (Liu et al., 2022)

ConvNeXt modernizes the standard ResNet with:
- Patchify stem (non-overlapping 4×4 convolutions)
- Inverted bottleneck (similar to Transformer's MLP)
- Depthwise separable convolutions
- Layer normalization instead of BatchNorm
- GELU activation
- Larger kernels (7×7)

This architecture is ideal for signature verification because:
1. Better captures fine stroke details through larger receptive fields
2. More efficient training with modern training recipes
3. Strong feature extraction for minute differences between genuine/forged
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List
from loguru import logger


class LayerNorm2d(nn.Module):
    """
    Layer Normalization for 2D feature maps (channels-first format)
    Used in ConvNeXt instead of BatchNorm for better training stability
    """

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        u = x.mean(1, keepdim=True)  # (B, 1, H, W)
        s = (x - u).pow(2).mean(1, keepdim=True)  # (B, 1, H, W)
        x = (x - u) / torch.sqrt(s + self.eps)  # (B, C, H, W)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class GRN(nn.Module):
    """
    Global Response Normalization (GRN) layer
    Introduced in ConvNeXt V2 for improved feature diversity
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Global feature norm
        Gx = torch.norm(x, p=2, dim=(2, 3), keepdim=True)
        Nx = Gx / (Gx.mean(dim=1, keepdim=True) + self.eps)
        return self.gamma * (x * Nx) + self.beta + x


class DropPath(nn.Module):
    """
    Drop paths (Stochastic Depth) per sample for regularization
    Used during training for better generalization
    """

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()  # binarize
        output = x.div(keep_prob) * random_tensor
        return output


class ConvNeXtBlock(nn.Module):
    """
    ConvNeXt Block with inverted bottleneck structure

    Architecture:
    1. Depthwise 7×7 conv (larger kernel for better receptive field)
    2. Layer Normalization
    3. Pointwise conv (channel expansion 4×)
    4. GELU activation
    5. GRN (Global Response Normalization)
    6. Pointwise conv (channel reduction)
    7. DropPath for regularization

    This design captures both local stroke patterns and global signature structure.
    """

    def __init__(
        self,
        dim: int,
        drop_path: float = 0.0,
        expansion_ratio: int = 4,
        use_grn: bool = True
    ):
        super().__init__()

        # Depthwise convolution with large 7×7 kernel
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm2d(dim)

        # Pointwise expansion (inverted bottleneck)
        hidden_dim = dim * expansion_ratio
        self.pwconv1 = nn.Conv2d(dim, hidden_dim, kernel_size=1)
        self.act = nn.GELU()

        # Optional GRN for feature diversity
        self.grn = GRN(hidden_dim) if use_grn else nn.Identity()

        # Pointwise reduction
        self.pwconv2 = nn.Conv2d(hidden_dim, dim, kernel_size=1)

        # Stochastic depth
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)

        x = residual + self.drop_path(x)
        return x


class ConvNeXtEncoder(nn.Module):
    """
    ConvNeXt Encoder for Signature Feature Extraction

    A modernized CNN architecture that combines the efficiency of CNNs
    with design principles from Vision Transformers.

    Configuration presets:
    - tiny:  depths=[3,3,9,3],  dims=[96,192,384,768]   ~28M params
    - small: depths=[3,3,27,3], dims=[96,192,384,768]   ~50M params
    - base:  depths=[3,3,27,3], dims=[128,256,512,1024] ~89M params

    For signature verification (relatively small images), 'tiny' or custom
    smaller configs are recommended to avoid overfitting.
    """

    def __init__(
        self,
        in_channels: int = 1,
        embedding_dim: int = 256,
        depths: List[int] = [3, 3, 9, 3],  # Number of blocks in each stage
        dims: List[int] = [96, 192, 384, 768],  # Channel dimensions per stage
        drop_path_rate: float = 0.1,
        dropout: float = 0.3,
        use_grn: bool = True
    ):
        """
        Initialize ConvNeXt Encoder

        Args:
            in_channels: Number of input channels (1 for grayscale signatures)
            embedding_dim: Output embedding dimension
            depths: Number of blocks in each stage
            dims: Channel dimensions for each stage
            drop_path_rate: Stochastic depth rate
            dropout: Dropout rate for final layers
            use_grn: Use Global Response Normalization
        """
        super().__init__()

        self.embedding_dim = embedding_dim
        self.num_stages = len(depths)

        # Patchify stem: 4×4 non-overlapping convolution
        # This is more efficient than the traditional conv+pool approach
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dims[0], kernel_size=4, stride=4),
            LayerNorm2d(dims[0])
        )

        # Stochastic depth decay rule
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # Build stages
        self.stages = nn.ModuleList()
        cur = 0

        for i in range(self.num_stages):
            # Downsample layer between stages (except first)
            if i > 0:
                downsample = nn.Sequential(
                    LayerNorm2d(dims[i-1]),
                    nn.Conv2d(dims[i-1], dims[i], kernel_size=2, stride=2)
                )
            else:
                downsample = nn.Identity()

            # Stage blocks
            blocks = nn.Sequential(*[
                ConvNeXtBlock(
                    dim=dims[i],
                    drop_path=dp_rates[cur + j],
                    use_grn=use_grn
                )
                for j in range(depths[i])
            ])

            self.stages.append(nn.Sequential(downsample, blocks))
            cur += depths[i]

        # Global average pooling + embedding head
        self.norm = LayerNorm2d(dims[-1])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Embedding projection
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(dims[-1], embedding_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim * 2, embedding_dim)
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights using truncated normal distribution"""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through ConvNeXt encoder

        Args:
            x: Input tensor (batch, 1, height, width)

        Returns:
            L2-normalized embedding (batch, embedding_dim)
        """
        # Stem
        x = self.stem(x)

        # Stages
        for stage in self.stages:
            x = stage(x)

        # Global pooling
        x = self.norm(x)
        x = self.avgpool(x)

        # Embedding
        x = self.head(x)

        # L2 normalize
        x = F.normalize(x, p=2, dim=1)

        return x

    def get_intermediate_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Get intermediate feature maps from each stage
        Useful for visualization and debugging

        Args:
            x: Input tensor

        Returns:
            List of feature maps from each stage
        """
        features = []

        x = self.stem(x)
        features.append(x.clone())

        for stage in self.stages:
            x = stage(x)
            features.append(x.clone())

        return features


class SiameseNetworkConvNeXt(nn.Module):
    """
    Siamese Network using ConvNeXt encoder for signature verification

    This is a drop-in replacement for SiameseNetwork/SiameseNetworkFCN
    with the ConvNeXt architecture for potentially better accuracy.

    ConvNeXt advantages for signature verification:
    1. Larger receptive fields (7×7 kernels) capture stroke patterns better
    2. Modern training recipes improve convergence
    3. Better gradient flow through residual connections
    4. Layer Normalization handles varying signature intensities well
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        dropout: float = 0.3,
        model_size: str = "tiny",
        drop_path_rate: float = 0.1
    ):
        """
        Initialize ConvNeXt Siamese Network

        Args:
            embedding_dim: Dimension of embedding vectors
            dropout: Dropout rate
            model_size: Model size preset ("tiny", "small", "base", "signature")
            drop_path_rate: Stochastic depth rate
        """
        super().__init__()

        # Model size configurations
        configs = {
            # Optimized for signature verification (smaller, less prone to overfit)
            "signature": {"depths": [2, 2, 6, 2], "dims": [64, 128, 256, 512]},
            # Standard ConvNeXt presets
            "tiny": {"depths": [3, 3, 9, 3], "dims": [96, 192, 384, 768]},
            "small": {"depths": [3, 3, 27, 3], "dims": [96, 192, 384, 768]},
            "base": {"depths": [3, 3, 27, 3], "dims": [128, 256, 512, 1024]},
        }

        if model_size not in configs:
            logger.warning(f"Unknown model size '{model_size}', using 'signature'")
            model_size = "signature"

        config = configs[model_size]

        self.encoder = ConvNeXtEncoder(
            in_channels=1,
            embedding_dim=embedding_dim,
            depths=config["depths"],
            dims=config["dims"],
            drop_path_rate=drop_path_rate,
            dropout=dropout
        )

        self.embedding_dim = embedding_dim
        self.input_size = None  # Accepts any size (FCN-style)
        self.model_size = model_size

    def forward_one(self, x: torch.Tensor) -> torch.Tensor:
        """Process one signature through the encoder"""
        return self.encoder(x)

    def forward(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for two signatures

        Args:
            img1: First signature image tensor
            img2: Second signature image tensor

        Returns:
            Tuple of (embedding1, embedding2, euclidean_distance)
        """
        embedding1 = self.forward_one(img1)
        embedding2 = self.forward_one(img2)
        euclidean_distance = F.pairwise_distance(embedding1, embedding2)
        return embedding1, embedding2, euclidean_distance

    def get_embedding(self, img: torch.Tensor) -> torch.Tensor:
        """Get embedding for a single signature"""
        self.eval()
        with torch.no_grad():
            if len(img.shape) == 3:
                img = img.unsqueeze(0)
            return self.forward_one(img)

    def calculate_similarity(
        self,
        embedding1: torch.Tensor,
        embedding2: torch.Tensor
    ) -> torch.Tensor:
        """Calculate cosine similarity between two embeddings"""
        return F.cosine_similarity(embedding1, embedding2, dim=1)


def load_model_convnext(
    weights_path: Optional[str] = None,
    embedding_dim: int = 256,
    dropout: float = 0.3,
    model_size: str = "signature",
    device: Optional[torch.device] = None
) -> SiameseNetworkConvNeXt:
    """
    Load ConvNeXt Siamese Network

    Args:
        weights_path: Path to model weights
        embedding_dim: Embedding dimension
        dropout: Dropout rate
        model_size: Model size preset
        device: Device to load model on

    Returns:
        Loaded SiameseNetworkConvNeXt model
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = SiameseNetworkConvNeXt(
        embedding_dim=embedding_dim,
        dropout=dropout,
        model_size=model_size
    )

    if weights_path:
        from pathlib import Path
        weights_file = Path(weights_path)
        if weights_file.exists():
            logger.info(f"Loading ConvNeXt model weights from: {weights_path}")
            checkpoint = torch.load(weights_file, map_location=device, weights_only=False)

            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                    logger.info(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint

            model.load_state_dict(state_dict)
            logger.info("ConvNeXt model weights loaded successfully")
        else:
            logger.warning(f"Weights file not found: {weights_path}. Using random initialization.")

    model = model.to(device)
    model.eval()

    return model

