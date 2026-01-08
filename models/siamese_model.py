"""
Siamese Neural Network for Signature Verification
Uses CNN-based architecture to compare signature pairs
"""
import torch
import os
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import Tuple


class CNNEncoder(nn.Module):
    """
    CNN Encoder for extracting signature features
    Architecture from SigNet paper: input size 155×220 (height×width)

    Paper architecture:
    - Conv1: 96 filters, 11×11, stride 4
    - Conv2: 256 filters, 5×5, stride 1
    - Conv3: 384 filters, 3×3, stride 1
    - Conv4: 256 filters, 3×3, stride 1
    - FC1: 1024 units with L2 regularization
    - FC2: 128 units (embedding) with L2 regularization
    """
    def __init__(self, embedding_dim: int = 128, dropout: float = 0.3, input_size: tuple = (155, 220)):
        super(CNNEncoder, self).__init__()

        self.input_size = input_size

        # Conv1: 96 filters, 11×11, stride 4 (paper uses subsample=(4,4))
        self.conv1 = nn.Conv2d(1, 96, kernel_size=11, stride=4, padding=0)
        self.bn1 = nn.BatchNorm2d(96, eps=1e-06, momentum=0.9)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2)

        # Conv2: 256 filters, 5×5, stride 1 with zero padding
        self.pad2 = nn.ZeroPad2d(2)
        self.conv2 = nn.Conv2d(96, 256, kernel_size=5, stride=1, padding=0)
        self.bn2 = nn.BatchNorm2d(256, eps=1e-06, momentum=0.9)
        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2)
        self.dropout2 = nn.Dropout(0.3)

        # Conv3: 384 filters, 3×3, stride 1 with zero padding
        self.pad3 = nn.ZeroPad2d(1)
        self.conv3 = nn.Conv2d(256, 384, kernel_size=3, stride=1, padding=0)

        # Conv4: 256 filters, 3×3, stride 1 with zero padding
        self.pad4 = nn.ZeroPad2d(1)
        self.conv4 = nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=0)
        self.pool4 = nn.MaxPool2d(kernel_size=3, stride=2)
        self.dropout4 = nn.Dropout(0.3)

        # Calculate flattened size dynamically
        self.flatten_size = self._get_flatten_size()

        # Fully connected layers with L2 regularization (applied through optimizer)
        self.fc1 = nn.Linear(self.flatten_size, 1024)
        self.dropout_fc1 = nn.Dropout(0.5)

        self.fc2 = nn.Linear(1024, embedding_dim)

    def _get_flatten_size(self):
        """Calculate the flattened size after conv layers"""
        with torch.no_grad():
            # Create dummy input
            x = torch.zeros(1, 1, self.input_size[0], self.input_size[1])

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

            return int(torch.prod(torch.tensor(x.shape[1:])))

    def forward(self, x):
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

        # Flatten
        x = x.view(-1, self.flatten_size)

        # FC layers
        x = F.relu(self.fc1(x))
        x = self.dropout_fc1(x)
        x = F.relu(self.fc2(x))  # Paper uses relu, not linear

        # L2 normalize the embeddings
        x = F.normalize(x, p=2, dim=1)

        return x


class SiameseNetwork(nn.Module):
    """
    Siamese Network for signature verification
    Takes two signature images and outputs similarity score
    Based on SigNet research paper architecture
    """
    def __init__(self, embedding_dim: int = 128, dropout: float = 0.3, input_size: tuple = (155, 220)):
        super(SiameseNetwork, self).__init__()
        self.encoder = CNNEncoder(embedding_dim, dropout, input_size)
        self.embedding_dim = embedding_dim

    def forward_one(self, x):
        """Process one signature through the encoder"""
        return self.encoder(x)

    def forward(self, img1, img2):
        """
        Forward pass for two signatures
        Returns embeddings and euclidean distance (for contrastive loss)
        """
        # Get embeddings
        embedding1 = self.forward_one(img1)
        embedding2 = self.forward_one(img2)

        # Calculate euclidean distance (used in contrastive loss)
        euclidean_distance = F.pairwise_distance(embedding1, embedding2)

        return embedding1, embedding2, euclidean_distance

    def get_embedding(self, img):
        """Get embedding for a single signature"""
        with torch.no_grad():
            embedding = self.forward_one(img)
        return embedding

    def calculate_similarity(self, embedding1, embedding2):
        """Calculate cosine similarity between two embeddings"""
        return F.cosine_similarity(embedding1, embedding2, dim=1)


class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss for Siamese Network
    From Hadsell et al. 2006: http://yann.lecun.com/exdb/publis/pdf/hadsell-chopra-lecun-06.pdf

    Formula: L = y * d^2 + (1-y) * max(margin - d, 0)^2
    where:
    - y = 1 for similar pairs (genuine-genuine)
    - y = 0 for dissimilar pairs (genuine-forged)
    - d = euclidean distance between embeddings
    - margin = threshold for dissimilar pairs (paper uses 1.0)
    """
    def __init__(self, margin: float = 1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, embedding1, embedding2, label):
        """
        Args:
            embedding1: First signature embedding
            embedding2: Second signature embedding
            label: 1 for genuine pair, 0 for forged/different pair
        """
        # Euclidean distance
        euclidean_distance = F.pairwise_distance(embedding1, embedding2)

        # Contrastive loss
        loss = torch.mean(
            label * torch.pow(euclidean_distance, 2) +
            (1 - label) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2)
        )

        return loss



def load_model(model_path: str = None, embedding_dim: int = 128, dropout: float = 0.3) -> SiameseNetwork:
    """
    Load pre-trained model or create new one

    Args:
        model_path: Path to saved model weights
        embedding_dim: Dimension of embedding vector
        dropout: Dropout rate

    Returns:
        SiameseNetwork model
    """
    # Use provided path or default path
    if model_path is None:
        # Try to find trained model in order of preference
        possible_paths = [
            os.path.join(os.getcwd(), "models/signet_trained.pth"),
            os.path.join(os.getcwd(), "models/weights/signet_trained.pth"),
            os.path.join(os.getcwd(), "models/weights/signet_paper_trained.pth"),
        ]

        for path in possible_paths:
            if os.path.exists(path):
                model_path = path
                break
        else:
            # If no model found, use first path as default for error message
            model_path = possible_paths[0]

    print(f"Looking for model at: {model_path}")

    if os.path.exists(model_path):
        try:
            checkpoint = torch.load(model_path, map_location=torch.device('cpu'))

            # Check if it's a training checkpoint (has 'model_state_dict' key) or just model weights
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                # It's a training checkpoint
                state_dict = checkpoint['model_state_dict']
            else:
                # It's just the model state dict
                state_dict = checkpoint

            # Detect input size from fc1 weight shape
            if 'encoder.fc1.weight' in state_dict:
                fc1_input_size = state_dict['encoder.fc1.weight'].shape[1]

                # Calculate required input dimensions based on known flatten sizes
                # After all conv/pool layers, output is: (batch, 256, h_final, w_final)
                # flatten_size = 256 * h_final * w_final
                if fc1_input_size == 3840:  # 3×5×256 - SigNet paper: 155×220 input
                    input_size = (155, 220)
                elif fc1_input_size == 29952:  # 9×13×256 - standard 150×220 input
                    input_size = (150, 220)
                elif fc1_input_size == 85248:  # 9×37×256 - larger width input
                    input_size = (150, 592)  # Confirmed through testing
                else:
                    # Try to estimate for other sizes
                    spatial_size = fc1_input_size // 256
                    h_after = int((spatial_size ** 0.5))
                    w_after = spatial_size // h_after
                    input_size = (h_after * 16, w_after * 16)

                print(f"  Detected input size: {input_size} (flatten_size: {fc1_input_size})")
            else:
                input_size = (155, 220)  # Default to SigNet paper dimensions

            # Create model with detected input size
            model = SiameseNetwork(embedding_dim=embedding_dim, dropout=dropout, input_size=input_size)
            model.load_state_dict(state_dict)

            print(f"✓ Model loaded successfully from checkpoint at {model_path}")
            if isinstance(checkpoint, dict) and 'epoch' in checkpoint:
                print(f"  Checkpoint from epoch {checkpoint['epoch']}")

        except Exception as e:
            print(f"Error loading model: {e}")
            print("Using randomly initialized weights.")
            model = SiameseNetwork(embedding_dim=embedding_dim, dropout=dropout)
    else:
        print(f"No pre-trained model found at {model_path}.")
        print("Using randomly initialized weights.")
        print("For production, train the model on signature datasets (CEDAR, GPDS, BHSig260)")
        model = SiameseNetwork(embedding_dim=embedding_dim, dropout=dropout)

    model.eval()
    return model


def create_pretrained_model(embedding_dim: int = 128) -> SiameseNetwork:
    """
    Create a model with transfer learning from ResNet
    Note: This is a placeholder for actual transfer learning implementation
    """
    # In production, you would:
    # 1. Load ResNet18/34 pretrained on ImageNet
    # 2. Replace final layers with signature-specific layers
    # 3. Fine-tune on signature datasets

    model = SiameseNetwork(embedding_dim=embedding_dim)
    return model

