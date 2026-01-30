"""
SigNet CNN Encoder and Siamese Network (Fixed Size)

Original SigNet architecture from the paper:
"SigNet: Convolutional Siamese Network for Writer Independent
 Offline Signature Verification" (Dey et al., 2017)

Architecture:
- Input: 155x220 grayscale images (FIXED SIZE)
- Conv1: 96 filters, 11×11, stride 4
- Conv2: 256 filters, 5×5, stride 1
- Conv3: 384 filters, 3×3, stride 1
- Conv4: 256 filters, 3×3, stride 1
- FC1: 1024 units with L2 regularization
- FC2: 128/256 units (embedding) with L2 regularization

The Siamese Network:
- Uses two identical encoders (shared weights)
- Computes embeddings for both signatures
- Returns Euclidean distance for contrastive loss training
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import Tuple, Optional
from loguru import logger


class CNNEncoder(nn.Module):
    """
    CNN Encoder for extracting signature features (FIXED SIZE INPUT)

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
            x: Input tensor of shape (batch, 1, 155, 220)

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
    Siamese Network for signature verification (FIXED SIZE INPUT)

    Takes two signature images and outputs similarity score.
    Based on SigNet research paper architecture.

    The network uses:
    - Two identical CNNEncoder branches (shared weights)
    - Computes Euclidean distance between embeddings
    - Trained with Contrastive Loss

    Usage:
        model = SiameseNetwork(embedding_dim=128)
        emb1, emb2, distance = model(img1, img2)
        # distance is low for same-person signatures
        # distance is high for different/forged signatures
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
            input_size: Input image size (height, width) - must be 155x220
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
            img1: First signature image tensor (batch, 1, 155, 220)
            img2: Second signature image tensor (batch, 1, 155, 220)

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
            Cosine similarity tensor (1.0 = identical, 0.0 = orthogonal)
        """
        return F.cosine_similarity(embedding1, embedding2, dim=1)


def load_siamese_cnn(
    weights_path: Optional[str] = None,
    embedding_dim: int = 256,
    dropout: float = 0.3,
    input_size: Tuple[int, int] = (155, 220),
    device: Optional[torch.device] = None
) -> SiameseNetwork:
    """
    Load Siamese Network (CNN) model with optional pretrained weights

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
            logger.info(f"Loading CNN Siamese model from: {weights_path}")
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

            # Try to load, handling potential mismatches
            try:
                model.load_state_dict(state_dict, strict=True)
            except RuntimeError as e:
                logger.warning(f"Strict loading failed, trying flexible loading: {e}")
                model.load_state_dict(state_dict, strict=False)

            logger.info("✓ CNN Siamese model weights loaded successfully")
        else:
            logger.warning(f"Weights file not found: {weights_path}")

    return model.to(device)


def save_siamese_cnn(
    model: SiameseNetwork,
    save_path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: Optional[int] = None,
    metrics: Optional[dict] = None
):
    """
    Save Siamese Network (CNN) model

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
        'input_size': model.input_size,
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

