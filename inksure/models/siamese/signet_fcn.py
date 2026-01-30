"""
SigNet FCN Encoder and Siamese Network (Any Input Size)

Fully Convolutional variant of SigNet that works with ANY input size.
Uses Global Average Pooling instead of fixed-size flattening.

Based on: "SigNet: Convolutional Siamese Network for Writer Independent
          Offline Signature Verification" (Dey et al., 2017)

Key differences from original SigNet:
- Uses Global Average Pooling instead of flatten
- 1x1 convolutions instead of FC layers
- Accepts ANY input size (minimum ~64x64)
- Preserves all signature details without resizing

Benefits:
- No detail loss from resizing
- Can handle varying signature sizes
- More flexible for different document types
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import Tuple, Optional
from loguru import logger


class CNNEncoderFCN(nn.Module):
    """
    Fully Convolutional CNN Encoder - Works with ANY input size!

    Uses Global Average Pooling instead of fixed-size flattening,
    allowing the model to process signatures of any resolution
    without resizing (preserves all detail).

    Minimum input size: approximately 64×64 (due to pooling layers)
    Recommended: Keep aspect ratio, min dimension >= 100 pixels
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        dropout: float = 0.3
    ):
        """
        Initialize FCN Encoder

        Args:
            embedding_dim: Dimension of output embedding vectors
            dropout: Dropout rate for regularization
        """
        super(CNNEncoderFCN, self).__init__()

        self.embedding_dim = embedding_dim

        # Conv1: 96 filters, 11×11, stride 4
        self.conv1 = nn.Conv2d(1, 96, kernel_size=11, stride=4, padding=5)
        self.bn1 = nn.BatchNorm2d(96, eps=1e-06, momentum=0.9)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Conv2: 256 filters, 5×5, stride 1
        self.conv2 = nn.Conv2d(96, 256, kernel_size=5, stride=1, padding=2)
        self.bn2 = nn.BatchNorm2d(256, eps=1e-06, momentum=0.9)
        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.dropout2 = nn.Dropout2d(dropout)

        # Conv3: 384 filters, 3×3, stride 1
        self.conv3 = nn.Conv2d(256, 384, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(384, eps=1e-06, momentum=0.9)

        # Conv4: 256 filters, 3×3, stride 1
        self.conv4 = nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(256, eps=1e-06, momentum=0.9)
        self.pool4 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.dropout4 = nn.Dropout2d(dropout)

        # Global Average Pooling - makes it size-independent!
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # 1x1 Convolutions (equivalent to FC layers but size-independent)
        self.fc_conv1 = nn.Conv2d(256, 1024, kernel_size=1)
        self.dropout_fc1 = nn.Dropout(0.5)
        self.fc_conv2 = nn.Conv2d(1024, embedding_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass - works with ANY input size!

        Args:
            x: Input tensor of shape (batch, 1, height, width)
               Height and width can be any size >= ~64

        Returns:
            L2-normalized embedding tensor of shape (batch, embedding_dim)
        """
        # Conv1 block
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)

        # Conv2 block
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        x = self.dropout2(x)

        # Conv3 block
        x = F.relu(self.bn3(self.conv3(x)))

        # Conv4 block
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool4(x)
        x = self.dropout4(x)

        # Global Average Pooling - reduces any spatial size to 1x1
        x = self.global_avg_pool(x)  # (batch, 256, 1, 1)

        # FC layers (as 1x1 convolutions)
        x = F.relu(self.fc_conv1(x))  # (batch, 1024, 1, 1)
        x = self.dropout_fc1(x)
        x = F.relu(self.fc_conv2(x))  # (batch, embedding_dim, 1, 1)

        # Flatten to (batch, embedding_dim)
        x = x.view(x.size(0), -1)

        # L2 normalize
        x = F.normalize(x, p=2, dim=1)

        return x


class SiameseNetworkFCN(nn.Module):
    """
    Fully Convolutional Siamese Network - Works with ANY input size!

    This version uses Global Average Pooling instead of fixed flattening,
    allowing it to process signatures of any resolution without resizing.

    Benefits:
    - No detail loss from resizing
    - Can handle varying signature sizes
    - More flexible for different document types

    Usage:
        model = SiameseNetworkFCN(embedding_dim=128)
        # These all work:
        emb1 = model.get_embedding(torch.randn(1, 1, 155, 220))  # Standard
        emb2 = model.get_embedding(torch.randn(1, 1, 400, 600))  # Large
        emb3 = model.get_embedding(torch.randn(1, 1, 100, 150))  # Small
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        dropout: float = 0.3
    ):
        """
        Initialize FCN Siamese Network

        Args:
            embedding_dim: Dimension of embedding vectors
            dropout: Dropout rate for regularization
        """
        super(SiameseNetworkFCN, self).__init__()
        self.encoder = CNNEncoderFCN(embedding_dim, dropout)
        self.embedding_dim = embedding_dim
        self.input_size = None  # Accepts any size!

    def forward_one(self, x: torch.Tensor) -> torch.Tensor:
        """Process one signature through the encoder"""
        return self.encoder(x)

    def forward(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for two signatures (can be different sizes!)

        Args:
            img1: First signature image tensor (any size)
            img2: Second signature image tensor (any size)

        Returns:
            Tuple of (embedding1, embedding2, euclidean_distance)
        """
        embedding1 = self.forward_one(img1)
        embedding2 = self.forward_one(img2)
        euclidean_distance = F.pairwise_distance(embedding1, embedding2)
        return embedding1, embedding2, euclidean_distance

    def get_embedding(self, img: torch.Tensor) -> torch.Tensor:
        """Get embedding for a single signature of any size"""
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


def load_siamese_fcn(
    weights_path: Optional[str] = None,
    embedding_dim: int = 256,
    dropout: float = 0.3,
    device: Optional[torch.device] = None
) -> SiameseNetworkFCN:
    """
    Load Siamese Network (FCN) model with optional pretrained weights

    Args:
        weights_path: Path to model weights file
        embedding_dim: Dimension of embedding vectors
        dropout: Dropout rate
        device: Device to load model on

    Returns:
        Loaded SiameseNetworkFCN model
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = SiameseNetworkFCN(
        embedding_dim=embedding_dim,
        dropout=dropout
    )

    if weights_path:
        weights_file = Path(weights_path)
        if weights_file.exists():
            logger.info(f"Loading FCN Siamese model from: {weights_path}")
            checkpoint = torch.load(weights_file, map_location=device, weights_only=False)

            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint

            try:
                model.load_state_dict(state_dict, strict=True)
            except RuntimeError as e:
                logger.warning(f"Strict loading failed, trying flexible loading: {e}")
                model.load_state_dict(state_dict, strict=False)

            logger.info("✓ FCN Siamese model weights loaded successfully")
        else:
            logger.warning(f"Weights file not found: {weights_path}")

    return model.to(device)


def save_siamese_fcn(
    model: SiameseNetworkFCN,
    save_path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: Optional[int] = None,
    metrics: Optional[dict] = None
):
    """
    Save Siamese Network (FCN) model

    Args:
        model: Model to save
        save_path: Path to save weights
        optimizer: Optional optimizer state
        epoch: Optional epoch number
        metrics: Optional training metrics
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'embedding_dim': model.embedding_dim,
    }

    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    if epoch is not None:
        checkpoint['epoch'] = epoch
    if metrics is not None:
        checkpoint['metrics'] = metrics

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, save_path)
    logger.info(f"Model saved to: {save_path}")

