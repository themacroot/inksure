"""
SigNet Siamese Neural Network for Signature Verification
Based on: SigNet: Convolutional Siamese Network for Writer Independent Offline Signature Verification

This module implements the CNN encoder and Siamese network architecture
as described in the SigNet research paper.

Architecture (Fixed Size - SigNet Original):
- Conv1: 96 filters, 11×11, stride 4
- Conv2: 256 filters, 5×5, stride 1
- Conv3: 384 filters, 3×3, stride 1
- Conv4: 256 filters, 3×3, stride 1
- FC1: 1024 units with L2 regularization
- FC2: 128 units (embedding) with L2 regularization
- Input size: 155×220 (height×width) grayscale images

Architecture (Fully Convolutional - Any Size):
- Same conv layers as above
- Global Average Pooling (replaces flatten)
- Conv1x1 layers (replaces FC layers)
- Accepts ANY input size (minimum ~64×64)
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


class CNNEncoder(nn.Module):
    """
    CNN Encoder for extracting signature features
    Architecture from SigNet paper: input size 155×220 (height×width)

    NOTE: This requires fixed input size. For variable sizes, use CNNEncoderFCN.
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        dropout: float = 0.3,
        input_size: Tuple[int, int] = (155, 220)
    ):
        """
        Initialize CNN Encoder

        Args:
            embedding_dim: Dimension of output embedding vectors
            dropout: Dropout rate for regularization
            input_size: Input image size (height, width)
        """
        super(CNNEncoder, self).__init__()

        self.input_size = input_size
        self.embedding_dim = embedding_dim

        # Conv1: 96 filters, 11×11, stride 4 (paper uses subsample=(4,4))
        self.conv1 = nn.Conv2d(1, 96, kernel_size=11, stride=4, padding=0)
        self.bn1 = nn.BatchNorm2d(96, eps=1e-06, momentum=0.9)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2)

        # Conv2: 256 filters, 5×5, stride 1 with zero padding
        self.pad2 = nn.ZeroPad2d(2)
        self.conv2 = nn.Conv2d(96, 256, kernel_size=5, stride=1, padding=0)
        self.bn2 = nn.BatchNorm2d(256, eps=1e-06, momentum=0.9)
        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2)
        self.dropout2 = nn.Dropout(dropout)

        # Conv3: 384 filters, 3×3, stride 1 with zero padding
        self.pad3 = nn.ZeroPad2d(1)
        self.conv3 = nn.Conv2d(256, 384, kernel_size=3, stride=1, padding=0)

        # Conv4: 256 filters, 3×3, stride 1 with zero padding
        self.pad4 = nn.ZeroPad2d(1)
        self.conv4 = nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=0)
        self.pool4 = nn.MaxPool2d(kernel_size=3, stride=2)
        self.dropout4 = nn.Dropout(dropout)

        # Calculate flattened size dynamically
        self._flatten_size = self._calculate_flatten_size()

        # Fully connected layers with L2 regularization (applied through optimizer)
        self.fc1 = nn.Linear(self._flatten_size, 1024)
        self.dropout_fc1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(1024, embedding_dim)

    def _calculate_flatten_size(self) -> int:
        """Calculate the flattened size after conv layers"""
        with torch.no_grad():
            x = torch.zeros(1, 1, self.input_size[0], self.input_size[1])
            x = self._forward_conv(x)
            return int(torch.prod(torch.tensor(x.shape[1:])))

    def _forward_conv(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through convolutional layers only"""
        # Conv1 block
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)

        # Conv2 block
        x = self.pad2(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)
        x = self.dropout2(x)

        # Conv3 block
        x = self.pad3(x)
        x = self.conv3(x)
        x = F.relu(x)

        # Conv4 block
        x = self.pad4(x)
        x = self.conv4(x)
        x = F.relu(x)
        x = self.pool4(x)
        x = self.dropout4(x)

        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through encoder

        Args:
            x: Input tensor of shape (batch, 1, height, width)

        Returns:
            L2-normalized embedding tensor of shape (batch, embedding_dim)
        """
        # Convolutional layers
        x = self._forward_conv(x)

        # Flatten
        x = x.view(-1, self._flatten_size)

        # FC layers
        x = F.relu(self.fc1(x))
        x = self.dropout_fc1(x)
        x = F.relu(self.fc2(x))

        # L2 normalize the embeddings
        x = F.normalize(x, p=2, dim=1)

        return x


class SiameseNetwork(nn.Module):
    """
    Siamese Network for signature verification
    Takes two signature images and outputs similarity score
    Based on SigNet research paper architecture
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        dropout: float = 0.3,
        input_size: Tuple[int, int] = (155, 220)
    ):
        """
        Initialize Siamese Network

        Args:
            embedding_dim: Dimension of embedding vectors
            dropout: Dropout rate for regularization
            input_size: Input image size (height, width)
        """
        super(SiameseNetwork, self).__init__()
        self.encoder = CNNEncoder(embedding_dim, dropout, input_size)
        self.embedding_dim = embedding_dim
        self.input_size = input_size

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
        """
        Get embedding for a single signature

        Args:
            img: Signature image tensor

        Returns:
            Embedding tensor
        """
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
        """
        Calculate cosine similarity between two embeddings

        Args:
            embedding1: First embedding tensor
            embedding2: Second embedding tensor

        Returns:
            Cosine similarity tensor
        """
        return F.cosine_similarity(embedding1, embedding2, dim=1)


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


class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss for Siamese Network training
    From Hadsell et al. 2006

    Formula: L = y * d^2 + (1-y) * max(margin - d, 0)^2
    where:
    - y = 1 for similar pairs (genuine-genuine)
    - y = 0 for dissimilar pairs (genuine-forged)
    - d = euclidean distance between embeddings
    - margin = threshold for dissimilar pairs (paper uses 1.0)
    """

    def __init__(self, margin: float = 1.0):
        """
        Initialize contrastive loss

        Args:
            margin: Margin for dissimilar pairs (default 1.0 per paper)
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
            embedding1: First signature embedding
            embedding2: Second signature embedding
            label: 1 for genuine pair, 0 for forged/different pair

        Returns:
            Loss tensor
        """
        euclidean_distance = F.pairwise_distance(embedding1, embedding2)

        # Contrastive loss formula
        loss_similar = label * torch.pow(euclidean_distance, 2)
        loss_dissimilar = (1 - label) * torch.pow(
            torch.clamp(self.margin - euclidean_distance, min=0.0), 2
        )

        return torch.mean(loss_similar + loss_dissimilar)


def load_model(
    weights_path: Optional[str] = None,
    embedding_dim: int = 256,
    dropout: float = 0.3,
    input_size: Tuple[int, int] = (155, 220),
    device: Optional[torch.device] = None
) -> SiameseNetwork:
    """
    Load Siamese Network model with optional pretrained weights

    Args:
        weights_path: Path to model weights file
        embedding_dim: Dimension of embedding vectors
        dropout: Dropout rate
        input_size: Input image size (height, width)
        device: Device to load model on

    Returns:
        Loaded SiameseNetwork model
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = SiameseNetwork(
        embedding_dim=embedding_dim,
        dropout=dropout,
        input_size=input_size
    )

    if weights_path:
        weights_file = Path(weights_path)
        if weights_file.exists():
            logger.info(f"Loading model weights from: {weights_path}")
            checkpoint = torch.load(weights_file, map_location=device, weights_only=False)

            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    # Checkpoint format from training (contains epoch, optimizer, etc.)
                    state_dict = checkpoint['model_state_dict']
                    logger.info(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    # Assume it's a direct state dict
                    state_dict = checkpoint
            else:
                state_dict = checkpoint

            model.load_state_dict(state_dict)
            logger.info("Model weights loaded successfully")
        else:
            logger.warning(f"Weights file not found: {weights_path}. Using random initialization.")

    model = model.to(device)
    model.eval()

    return model


def save_model(model: SiameseNetwork, save_path: str) -> None:
    """
    Save model weights to file

    Args:
        model: Model to save
        save_path: Path to save weights
    """
    save_file = Path(save_path)
    save_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_file)
    logger.info(f"Model saved to: {save_path}")


def load_model_fcn(
    weights_path: Optional[str] = None,
    embedding_dim: int = 256,
    dropout: float = 0.3,
    device: Optional[torch.device] = None
) -> SiameseNetworkFCN:
    """
    Load Fully Convolutional Siamese Network (works with any input size!)

    This model doesn't require resizing - it can process signatures
    of any resolution while preserving all details.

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
            logger.info(f"Loading FCN model weights from: {weights_path}")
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

            # Use strict=False to allow loading even if architecture differs slightly
            # This handles cases where FCN weights have different layer names
            try:
                model.load_state_dict(state_dict, strict=True)
                logger.info("FCN model weights loaded successfully (strict)")
            except RuntimeError as e:
                logger.warning(f"Strict loading failed, trying non-strict: {e}")
                # Try to load compatible layers only
                model_dict = model.state_dict()
                # Filter out incompatible keys
                compatible_dict = {k: v for k, v in state_dict.items()
                                   if k in model_dict and v.shape == model_dict[k].shape}
                incompatible = set(state_dict.keys()) - set(compatible_dict.keys())
                if incompatible:
                    logger.warning(f"Skipped incompatible weights: {incompatible}")
                model_dict.update(compatible_dict)
                model.load_state_dict(model_dict)
                logger.info(f"FCN model weights loaded (partial: {len(compatible_dict)}/{len(state_dict)} layers)")
        else:
            logger.warning(f"Weights file not found: {weights_path}. Using random initialization.")

    model = model.to(device)
    model.eval()

    return model


