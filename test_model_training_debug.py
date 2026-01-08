"""
Test script to visualize CNN model outputs during training
Shows intermediate activations, embeddings, and training metrics step-by-step
"""
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for saving figures
from loguru import logger
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from app.models.train import SignaturePairDataset
from models.siamese_model import SiameseNetwork, ContrastiveLoss
from torch.utils.data import DataLoader


class ModelDebugger:
    """Helper class to capture and visualize intermediate outputs"""

    def __init__(self, model, output_dir):
        self.model = model
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.activations = {}
        self.hooks = []

    def register_hooks(self):
        """Register forward hooks to capture intermediate activations"""

        def get_activation(name):
            def hook(model, input, output):
                self.activations[name] = output.detach()
            return hook

        # Register hooks for each layer
        layer_names = []
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.BatchNorm2d, nn.ReLU, nn.MaxPool2d, nn.Dropout, nn.Linear)):
                hook = module.register_forward_hook(get_activation(name))
                self.hooks.append(hook)
                layer_names.append(name)

        logger.info(f"Registered hooks for {len(layer_names)} layers:")
        for name in layer_names:
            logger.info(f"  - {name}")

        return layer_names

    def remove_hooks(self):
        """Remove all registered hooks"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.activations = {}

    def visualize_conv_layer(self, activation, layer_name, sample_idx, img_idx):
        """Visualize convolutional layer activations"""
        if len(activation.shape) != 4:  # Not a conv layer
            return None

        # activation shape: [batch, channels, height, width]
        act = activation[0].cpu().numpy()  # Get first sample
        n_filters = min(16, act.shape[0])  # Show up to 16 filters

        # Create grid of activation maps
        n_cols = 4
        n_rows = (n_filters + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, n_rows * 3))
        if n_rows == 1:
            axes = axes.reshape(1, -1)

        for idx in range(n_filters):
            row = idx // n_cols
            col = idx % n_cols

            ax = axes[row, col]
            im = ax.imshow(act[idx], cmap='viridis')
            ax.set_title(f'Filter {idx}', fontsize=8)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046)

        # Hide unused subplots
        for idx in range(n_filters, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            axes[row, col].axis('off')

        plt.suptitle(f'{layer_name} - Image {img_idx}\nShape: {act.shape}', fontsize=12, fontweight='bold')
        plt.tight_layout()

        output_file = self.output_dir / f"sample_{sample_idx}_img{img_idx}_{layer_name.replace('.', '_')}.png"
        plt.savefig(output_file, dpi=100, bbox_inches='tight')
        plt.close()

        return output_file

    def visualize_embeddings(self, emb1, emb2, label, sample_idx):
        """Visualize embedding vectors"""
        emb1_np = emb1[0].cpu().detach().numpy()
        emb2_np = emb2[0].cpu().detach().numpy()

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Plot 1: Embedding vectors as bar charts
        axes[0, 0].bar(range(len(emb1_np)), emb1_np, alpha=0.7, label='Image 1')
        axes[0, 0].set_title('Image 1 Embedding Vector', fontweight='bold')
        axes[0, 0].set_xlabel('Dimension')
        axes[0, 0].set_ylabel('Value')
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].bar(range(len(emb2_np)), emb2_np, alpha=0.7, label='Image 2', color='orange')
        axes[0, 1].set_title('Image 2 Embedding Vector', fontweight='bold')
        axes[0, 1].set_xlabel('Dimension')
        axes[0, 1].set_ylabel('Value')
        axes[0, 1].grid(True, alpha=0.3)

        # Plot 2: Both embeddings overlaid
        x = np.arange(len(emb1_np))
        axes[1, 0].plot(x, emb1_np, 'b-', alpha=0.7, label='Image 1', linewidth=2)
        axes[1, 0].plot(x, emb2_np, 'r-', alpha=0.7, label='Image 2', linewidth=2)
        axes[1, 0].set_title('Embedding Comparison', fontweight='bold')
        axes[1, 0].set_xlabel('Dimension')
        axes[1, 0].set_ylabel('Value')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # Plot 3: Statistics
        euclidean_dist = np.linalg.norm(emb1_np - emb2_np)
        cosine_sim = np.dot(emb1_np, emb2_np) / (np.linalg.norm(emb1_np) * np.linalg.norm(emb2_np))

        stats_text = f"""
Embedding Statistics:
━━━━━━━━━━━━━━━━━━━━━━━━━━
Label: {label.item()} ({'Similar' if label.item() == 1 else 'Dissimilar'})

Image 1 Embedding:
  - Mean: {emb1_np.mean():.4f}
  - Std: {emb1_np.std():.4f}
  - Min: {emb1_np.min():.4f}
  - Max: {emb1_np.max():.4f}
  - L2 Norm: {np.linalg.norm(emb1_np):.4f}

Image 2 Embedding:
  - Mean: {emb2_np.mean():.4f}
  - Std: {emb2_np.std():.4f}
  - Min: {emb2_np.min():.4f}
  - Max: {emb2_np.max():.4f}
  - L2 Norm: {np.linalg.norm(emb2_np):.4f}

Distance Metrics:
  - Euclidean Distance: {euclidean_dist:.4f}
  - Cosine Similarity: {cosine_sim:.4f}
        """

        axes[1, 1].text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
                       verticalalignment='center', transform=axes[1, 1].transAxes)
        axes[1, 1].axis('off')

        label_text = "Similar (Label=1)" if label.item() == 1 else "Dissimilar (Label=0)"
        plt.suptitle(f'Embedding Analysis - Sample {sample_idx} ({label_text})', fontsize=14, fontweight='bold')
        plt.tight_layout()

        output_file = self.output_dir / f"sample_{sample_idx}_embeddings.png"
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()

        logger.info(f"✓ Saved embedding visualization: {output_file}")
        logger.info(f"  Euclidean Distance: {euclidean_dist:.4f}")
        logger.info(f"  Cosine Similarity: {cosine_sim:.4f}")

        return output_file


def test_forward_pass(data_dir: str, output_dir: str = "logs/model_training_debug", num_samples: int = 2):
    """
    Test forward pass through the model and visualize intermediate outputs
    """
    logger.info("=" * 80)
    logger.info("CNN MODEL FORWARD PASS TEST")
    logger.info("=" * 80)

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load dataset
    logger.info(f"\nLoading dataset from {data_dir}...")
    dataset = SignaturePairDataset(data_dir)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    # Initialize model
    logger.info("\nInitializing Siamese Network...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    model = SiameseNetwork(embedding_dim=128)
    model = model.to(device)
    model.eval()

    # Print model architecture
    logger.info("\nModel Architecture:")
    logger.info(str(model))

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"\nTotal parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")

    # Create debugger
    debugger = ModelDebugger(model, output_path)
    layer_names = debugger.register_hooks()

    # Process samples
    logger.info(f"\nProcessing {num_samples} sample(s)...")

    for sample_idx, (img1, img2, label) in enumerate(dataloader):
        if sample_idx >= num_samples:
            break

        logger.info(f"\n{'=' * 80}")
        logger.info(f"SAMPLE {sample_idx}")
        logger.info(f"{'=' * 80}")
        logger.info(f"Label: {label.item()} ({'Similar' if label.item() == 1 else 'Dissimilar'})")

        # Move to device
        img1 = img1.to(device)
        img2 = img2.to(device)
        label = label.to(device)

        logger.info(f"\nInput shapes:")
        logger.info(f"  Image 1: {img1.shape}")
        logger.info(f"  Image 2: {img2.shape}")

        # Save input images
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].imshow(img1[0, 0].cpu().numpy(), cmap='gray')
        axes[0].set_title('Input Image 1')
        axes[0].axis('off')
        axes[1].imshow(img2[0, 0].cpu().numpy(), cmap='gray')
        axes[1].set_title('Input Image 2')
        axes[1].axis('off')
        label_text = "Similar (Label=1)" if label.item() == 1 else "Dissimilar (Label=0)"
        plt.suptitle(f'Sample {sample_idx} - {label_text}', fontsize=12, fontweight='bold')
        plt.tight_layout()
        input_file = output_path / f"sample_{sample_idx}_inputs.png"
        plt.savefig(input_file, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"✓ Saved input images: {input_file}")

        # Forward pass
        logger.info("\nRunning forward pass...")
        with torch.no_grad():
            emb1, emb2, distance = model(img1, img2)

        logger.info(f"\nOutput embeddings:")
        logger.info(f"  Embedding 1 shape: {emb1.shape}")
        logger.info(f"  Embedding 2 shape: {emb2.shape}")
        logger.info(f"  Euclidean distance: {distance.item():.4f}")

        # Visualize embeddings
        debugger.visualize_embeddings(emb1, emb2, label, sample_idx)

        # Visualize key convolutional layers
        logger.info("\nVisualizing convolutional layer activations...")
        conv_layers = [name for name in layer_names if 'conv' in name.lower()]

        for layer_name in conv_layers[:5]:  # Show first 5 conv layers
            if layer_name in debugger.activations:
                logger.info(f"  Processing layer: {layer_name}")
                logger.info(f"    Activation shape: {debugger.activations[layer_name].shape}")

                # Note: activations contain both images concatenated if processed together
                # We'll visualize them separately by running through the backbone
                output_file = debugger.visualize_conv_layer(
                    debugger.activations[layer_name],
                    layer_name,
                    sample_idx,
                    img_idx=1
                )
                if output_file:
                    logger.info(f"    ✓ Saved: {output_file}")

        # Clear activations for next sample
        debugger.activations = {}

    # Cleanup
    debugger.remove_hooks()

    logger.info(f"\n{'=' * 80}")
    logger.info(f"✓ Forward pass test completed")
    logger.info(f"✓ All visualizations saved to: {output_path}")
    logger.info(f"{'=' * 80}")


def test_training_step(data_dir: str, output_dir: str = "logs/model_training_debug", num_batches: int = 5):
    """
    Test actual training steps and visualize loss progression
    """
    logger.info("\n" + "=" * 80)
    logger.info("TRAINING STEP TEST")
    logger.info("=" * 80)

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load dataset
    logger.info(f"\nLoading dataset from {data_dir}...")
    dataset = SignaturePairDataset(data_dir)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    # Initialize model
    logger.info("\nInitializing model and optimizer...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    model = SiameseNetwork(embedding_dim=128)
    model = model.to(device)
    model.train()

    # Loss and optimizer
    criterion = ContrastiveLoss(margin=1.0)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=1e-4, alpha=0.9, eps=1e-8, weight_decay=5e-4)

    # Training loop
    logger.info(f"\nRunning {num_batches} training steps...")

    batch_losses = []
    similar_losses = []
    dissimilar_losses = []

    for batch_idx, (img1, img2, labels) in enumerate(dataloader):
        if batch_idx >= num_batches:
            break

        # Move to device
        img1 = img1.to(device)
        img2 = img2.to(device)
        labels = labels.to(device)

        # Forward pass
        emb1, emb2, distances_euclidean = model(img1, img2)
        loss = criterion(emb1, emb2, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Track metrics
        batch_losses.append(loss.item())

        # Separate losses by label
        similar_mask = labels == 1
        dissimilar_mask = labels == 0

        if similar_mask.any():
            similar_loss = criterion(emb1[similar_mask], emb2[similar_mask], labels[similar_mask])
            similar_losses.append(similar_loss.item())

        if dissimilar_mask.any():
            dissimilar_loss = criterion(emb1[dissimilar_mask], emb2[dissimilar_mask], labels[dissimilar_mask])
            dissimilar_losses.append(dissimilar_loss.item())

        # Compute distances
        distances = torch.nn.functional.pairwise_distance(emb1, emb2)

        logger.info(f"\nBatch {batch_idx}:")
        logger.info(f"  Loss: {loss.item():.4f}")
        logger.info(f"  Labels: {labels.tolist()}")
        logger.info(f"  Distances: {distances.tolist()}")
        logger.info(f"  Similar pairs: {similar_mask.sum().item()}")
        logger.info(f"  Dissimilar pairs: {dissimilar_mask.sum().item()}")

    # Plot training metrics
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Plot 1: Overall loss
    axes[0, 0].plot(batch_losses, 'b-o', linewidth=2, markersize=6)
    axes[0, 0].set_title('Overall Loss per Batch', fontweight='bold')
    axes[0, 0].set_xlabel('Batch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].grid(True, alpha=0.3)

    # Plot 2: Similar vs Dissimilar losses
    axes[0, 1].plot(similar_losses, 'g-o', label='Similar Pairs', linewidth=2, markersize=6)
    axes[0, 1].plot(dissimilar_losses, 'r-o', label='Dissimilar Pairs', linewidth=2, markersize=6)
    axes[0, 1].set_title('Loss by Pair Type', fontweight='bold')
    axes[0, 1].set_xlabel('Batch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: Loss statistics
    stats_text = f"""
Training Statistics ({num_batches} batches):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Overall Loss:
  - Mean: {np.mean(batch_losses):.4f}
  - Std: {np.std(batch_losses):.4f}
  - Min: {np.min(batch_losses):.4f}
  - Max: {np.max(batch_losses):.4f}

Similar Pairs Loss:
  - Mean: {np.mean(similar_losses) if similar_losses else 0:.4f}
  - Std: {np.std(similar_losses) if similar_losses else 0:.4f}

Dissimilar Pairs Loss:
  - Mean: {np.mean(dissimilar_losses) if dissimilar_losses else 0:.4f}
  - Std: {np.std(dissimilar_losses) if dissimilar_losses else 0:.4f}

Batch Size: 4
Learning Rate: 1e-4
Optimizer: RMSprop
    """

    axes[1, 0].text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
                   verticalalignment='center', transform=axes[1, 0].transAxes)
    axes[1, 0].axis('off')

    # Plot 4: Loss distribution
    axes[1, 1].hist(batch_losses, bins=10, alpha=0.7, edgecolor='black')
    axes[1, 1].set_title('Loss Distribution', fontweight='bold')
    axes[1, 1].set_xlabel('Loss')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].grid(True, alpha=0.3, axis='y')

    plt.suptitle('Training Metrics Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()

    metrics_file = output_path / "training_metrics.png"
    plt.savefig(metrics_file, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"\n✓ Saved training metrics: {metrics_file}")
    logger.info(f"\n{'=' * 80}")
    logger.info(f"✓ Training step test completed")
    logger.info(f"{'=' * 80}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test and visualize CNN model training")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/signatures/train",
        help="Path to dataset directory"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="logs/model_training_debug",
        help="Directory to save visualization outputs"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=2,
        help="Number of samples to visualize for forward pass"
    )
    parser.add_argument(
        "--num-batches",
        type=int,
        default=5,
        help="Number of training batches to visualize"
    )

    args = parser.parse_args()

    # Run all tests
    logger.info("Starting CNN model training debug tests...")

    # Test 1: Forward pass with visualization
    test_forward_pass(args.data_dir, args.output_dir, args.num_samples)

    # Test 2: Training steps
    test_training_step(args.data_dir, args.output_dir, args.num_batches)

    logger.info("\n" + "=" * 80)
    logger.info("✓ ALL MODEL TRAINING TESTS COMPLETED")
    logger.info(f"✓ Visualizations saved to: {args.output_dir}")
    logger.info("=" * 80)

