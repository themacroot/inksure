"""
Siamese Model Training Script
Based on SigNet research paper training methodology

Supports Siamese model types:
- "fixed": Original SigNet (requires 155×220 input)
- "fcn": Fully Convolutional (any input size, no resizing needed)
- "convnext": Modern ConvNeXt-based Siamese network

For DaGAM classifier training, use train_dagam_classifier.py instead.

Training Parameters from Paper:
- Optimizer: RMSprop with lr=1e-4, rho=0.9, epsilon=1e-08
- Batch size: 128 (default), configurable for GPU memory
- Epochs: 20 (default)
- Contrastive loss margin: 1.0
- L2 regularization: 0.0005
- Random seed: 1337
"""
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, Union, Literal
from loguru import logger
import random
import time

# Import from new modular structure
from ..models.siamese import (
    SiameseNetwork,
    SiameseNetworkFCN,
    SiameseNetworkConvNeXt,
    ContrastiveLoss,
)
from ..models.siamese.signet_cnn import save_siamese_cnn as save_model
from ..config import Settings, TrainingConfig
from .dataset import SignaturePairDataset


def set_random_seeds(seed: int = 1337):
    """Set random seeds for reproducibility"""
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def create_data_loaders(
    train_dir: str,
    val_dir: str,
    batch_size: int,
    target_size: Tuple[int, int] = (155, 220),
    num_workers: int = 4,
    pin_memory: bool = True,
    use_preprocessing: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation data loaders

    Args:
        train_dir: Path to training data
        val_dir: Path to validation data
        batch_size: Batch size
        target_size: Image target size (ignored if use_preprocessing handles it)
        num_workers: Number of data loading workers
        pin_memory: Pin memory for faster GPU transfer
        use_preprocessing: Use full preprocessing pipeline

    Returns:
        Tuple of (train_loader, val_loader)
    """
    train_dataset = SignaturePairDataset(
        train_dir,
        target_size=target_size,
        use_preprocessing=use_preprocessing
    )
    val_dataset = SignaturePairDataset(
        val_dir,
        target_size=target_size,
        use_preprocessing=use_preprocessing
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=num_workers > 0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=num_workers > 0
    )

    return train_loader, val_loader


def train_epoch(
    model: SiameseNetwork,
    train_loader: DataLoader,
    criterion: ContrastiveLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    use_amp: bool = True,
    log_interval: int = 10
) -> Dict[str, float]:
    """
    Train for one epoch

    Args:
        model: Siamese network model
        train_loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device
        scaler: GradScaler for mixed precision
        use_amp: Use automatic mixed precision
        log_interval: Log every N batches (default: 10)

    Returns:
        Dictionary with training metrics
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    batch_start_time = time.time()

    total_batches = len(train_loader)

    for batch_idx, (img1, img2, labels) in enumerate(train_loader):
        img1 = img1.to(device, non_blocking=True)
        img2 = img2.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        if use_amp and scaler is not None:
            with torch.cuda.amp.autocast():
                emb1, emb2, distance = model(img1, img2)
                loss = criterion(emb1, emb2, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            emb1, emb2, distance = model(img1, img2)
            loss = criterion(emb1, emb2, labels)
            loss.backward()
            optimizer.step()

        batch_loss = loss.item()
        total_loss += batch_loss

        # Calculate accuracy (using distance threshold)
        # Normalize shapes to prevent broadcasting issues
        labels = labels.float().view(-1)
        distance = distance.view(-1)
        predictions = (distance < 0.5).float()
        batch_correct = (predictions == labels).sum().item()
        batch_size = labels.numel()
        correct += batch_correct
        total += batch_size

        # Log batch progress
        if (batch_idx + 1) % log_interval == 0 or (batch_idx + 1) == total_batches:
            batch_time = time.time() - batch_start_time
            batch_accuracy = batch_correct / batch_size if batch_size > 0 else 0.0
            avg_loss_so_far = total_loss / (batch_idx + 1)
            avg_accuracy_so_far = correct / total if total > 0 else 0.0

            logger.info(
                f"    Batch [{batch_idx + 1:4d}/{total_batches}] | "
                f"Loss: {batch_loss:.6f} (avg: {avg_loss_so_far:.6f}) | "
                f"Acc: {batch_accuracy:.2%} (avg: {avg_accuracy_so_far:.2%}) | "
                f"Time: {batch_time:.2f}s"
            )
            batch_start_time = time.time()

    avg_loss = total_loss / len(train_loader)
    accuracy = correct / total if total > 0 else 0.0

    return {
        'loss': avg_loss,
        'accuracy': accuracy
    }


def validate(
    model: SiameseNetwork,
    val_loader: DataLoader,
    criterion: ContrastiveLoss,
    device: torch.device,
    log_interval: int = 10
) -> Dict[str, float]:
    """
    Validate model

    Args:
        model: Siamese network model
        val_loader: Validation data loader
        criterion: Loss function
        device: Device
        log_interval: Log every N batches (default: 10)

    Returns:
        Dictionary with validation metrics
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    batch_start_time = time.time()

    total_batches = len(val_loader)

    with torch.no_grad():
        for batch_idx, (img1, img2, labels) in enumerate(val_loader):
            img1 = img1.to(device, non_blocking=True)
            img2 = img2.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            emb1, emb2, distance = model(img1, img2)
            loss = criterion(emb1, emb2, labels)

            batch_loss = loss.item()
            total_loss += batch_loss

            # Normalize shapes to prevent broadcasting issues
            labels = labels.float().view(-1)
            distance = distance.view(-1)
            predictions = (distance < 0.5).float()
            batch_correct = (predictions == labels).sum().item()
            batch_size = labels.numel()
            correct += batch_correct
            total += batch_size

            # Log batch progress
            if (batch_idx + 1) % log_interval == 0 or (batch_idx + 1) == total_batches:
                batch_time = time.time() - batch_start_time
                batch_accuracy = batch_correct / batch_size if batch_size > 0 else 0.0
                avg_loss_so_far = total_loss / (batch_idx + 1)
                avg_accuracy_so_far = correct / total if total > 0 else 0.0

                logger.info(
                    f"    Batch [{batch_idx + 1:4d}/{total_batches}] | "
                    f"Loss: {batch_loss:.6f} (avg: {avg_loss_so_far:.6f}) | "
                    f"Acc: {batch_accuracy:.2%} (avg: {avg_accuracy_so_far:.2%}) | "
                    f"Time: {batch_time:.2f}s"
                )
                batch_start_time = time.time()

    avg_loss = total_loss / len(val_loader) if len(val_loader) > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0

    return {
        'loss': avg_loss,
        'accuracy': accuracy
    }


def train_model(
    train_dir: str,
    val_dir: Optional[str] = None,
    config: Optional[TrainingConfig] = None,
    settings: Optional[Settings] = None,
    model_type: Optional[Literal["fixed", "fcn", "convnext", "dagam"]] = None
) -> Union[SiameseNetwork, SiameseNetworkFCN, SiameseNetworkConvNeXt, SiameseNetworkDaGAM]:
    """
    Train Siamese Network model

    Args:
        train_dir: Path to training data
        val_dir: Path to validation data (optional)
        config: Training configuration
        settings: Full settings object (alternative to config)
        model_type: Model architecture to use:
                   - "fixed": Original SigNet (requires resize to 155x220)
                   - "fcn": Fully Convolutional (any input size)
                   - "convnext": ConvNeXt-based encoder (modern, efficient)
                   - "dagam": DaGAM-Trans with dual graph attention (recommended for high-value)
                   If None, uses settings.model.type or defaults to "fixed"

    Returns:
        Trained model (SiameseNetwork or SiameseNetworkFCN)
    """
    # Get configuration
    if config is None:
        if settings is not None:
            config = settings.training
        else:
            config = TrainingConfig()

    # Get model type - explicit parameter takes priority over settings
    if model_type is None:
        if settings and hasattr(settings.model, 'type'):
            model_type = settings.model.type
        else:
            model_type = "fixed"  # default

    # Set random seeds
    set_random_seeds(config.random_seed)

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        # Enable cuDNN optimizations
        torch.backends.cudnn.benchmark = True

    # Log configuration
    logger.info("Training Configuration:")
    logger.info(f"  Model type: {model_type}")
    logger.info(f"  Epochs: {config.epochs}")
    logger.info(f"  Batch size: {config.batch_size}")
    logger.info(f"  Learning rate: {config.learning_rate}")
    logger.info(f"  Weight decay: {config.weight_decay}")
    logger.info(f"  Mixed precision: {config.use_amp}")

    # Create data loaders
    if val_dir is None:
        val_dir = train_dir.replace('train', 'val')

    target_size = (155, 220)  # SigNet paper standard
    if settings:
        target_size = settings.model.input_size

    train_loader, val_loader = create_data_loaders(
        train_dir=train_dir,
        val_dir=val_dir,
        batch_size=config.batch_size,
        target_size=target_size,
        num_workers=config.num_workers,
        pin_memory=True,
        use_preprocessing=True  # Use same preprocessing as serving
    )

    logger.info(f"Training samples: {len(train_loader.dataset)}")
    logger.info(f"Validation samples: {len(val_loader.dataset)}")

    # Initialize model based on type
    embedding_dim = 128
    dropout = 0.3
    if settings:
        embedding_dim = settings.model.embedding_dim
        dropout = settings.model.dropout

    if model_type == "dagam":
        logger.info("Creating DaGAM-Trans model (dual graph attention, recommended for high-value)")
        dagam_size = getattr(settings.model, 'dagam_size', 'base') if settings else 'base'
        logger.info(f"  DaGAM size: {dagam_size}")
        model = SiameseNetworkDaGAM(
            embedding_dim=embedding_dim,
            dropout=dropout,
            model_size=dagam_size
        ).to(device)
    elif model_type == "convnext":
        logger.info("Creating ConvNeXt model (modern architecture)")
        convnext_size = getattr(settings.model, 'convnext_size', 'signature') if settings else 'signature'
        logger.info(f"  ConvNeXt size: {convnext_size}")
        model = SiameseNetworkConvNeXt(
            embedding_dim=embedding_dim,
            dropout=dropout,
            model_size=convnext_size
        ).to(device)
    elif model_type == "fcn":
        logger.info("Creating FCN model (any input size, no resizing needed)")
        model = SiameseNetworkFCN(
            embedding_dim=embedding_dim,
            dropout=dropout
        ).to(device)
    else:
        logger.info(f"Creating fixed-size model (input: {target_size})")
        model = SiameseNetwork(
            embedding_dim=embedding_dim,
            dropout=dropout,
            input_size=target_size
        ).to(device)

    # Log model parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  Total parameters: {total_params:,}")
    logger.info(f"  Trainable parameters: {trainable_params:,}")

    # Loss function
    criterion = ContrastiveLoss(margin=config.contrastive_margin)

    # Optimizer (SigNet paper: RMSprop)
    optimizer = optim.RMSprop(
        model.parameters(),
        lr=config.learning_rate,
        alpha=config.rho,
        eps=config.epsilon,
        weight_decay=config.weight_decay
    )

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler() if config.use_amp and torch.cuda.is_available() else None

    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    epoch = 0

    logger.info("Starting training...")
    logger.info("=" * 80)

    for epoch in range(config.epochs):
        # Log epoch start
        logger.info(f"\n{'=' * 80}")
        logger.info(f"EPOCH {epoch + 1}/{config.epochs}")
        logger.info(f"{'=' * 80}")

        epoch_start = time.time()

        # Train
        logger.info("Training phase...")
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, scaler, config.use_amp, config.log_interval
        )
        logger.info(f"  Train Loss: {train_metrics['loss']:.6f} | Train Accuracy: {train_metrics['accuracy']:.4f}")

        # Validate
        logger.info("Validation phase...")
        val_metrics = validate(model, val_loader, criterion, device, config.log_interval)
        logger.info(f"  Val Loss: {val_metrics['loss']:.6f} | Val Accuracy: {val_metrics['accuracy']:.4f}")

        # Get current learning rate
        current_lr = optimizer.param_groups[0]['lr']

        # Update scheduler
        scheduler.step(val_metrics['loss'])

        epoch_time = time.time() - epoch_start

        # Log comprehensive epoch summary
        logger.info(f"\n{'-' * 80}")
        logger.info(f"Epoch {epoch + 1}/{config.epochs} Summary:")
        logger.info(f"  Training:")
        logger.info(f"    Loss: {train_metrics['loss']:.6f}")
        logger.info(f"    Accuracy: {train_metrics['accuracy']:.2%}")
        logger.info(f"  Validation:")
        logger.info(f"    Loss: {val_metrics['loss']:.6f}")
        logger.info(f"    Accuracy: {val_metrics['accuracy']:.2%}")
        logger.info(f"  Learning Rate: {current_lr:.2e}")
        logger.info(f"  Epoch Time: {epoch_time:.2f}s")
        logger.info(f"  Best Val Loss: {best_val_loss:.6f}")
        logger.info(f"  Patience Counter: {patience_counter}/{config.early_stop_patience}")

        # Save best model
        if val_metrics['loss'] < best_val_loss:
            improvement = best_val_loss - val_metrics['loss']
            best_val_loss = val_metrics['loss']
            patience_counter = 0
            save_model(model, config.save_path)
            logger.info(f"  ✓ NEW BEST MODEL! Improvement: {improvement:.6f}")
            logger.info(f"    Model saved to: {config.save_path}")
        else:
            patience_counter += 1
            logger.info(f"  No improvement (patience: {patience_counter}/{config.early_stop_patience})")

        logger.info(f"{'-' * 80}")

        # Early stopping
        if patience_counter >= config.early_stop_patience:
            logger.info(f"\n{'!' * 80}")
            logger.info(f"Early stopping triggered after {epoch + 1} epochs")
            logger.info(f"No improvement for {config.early_stop_patience} consecutive epochs")
            logger.info(f"{'!' * 80}")
            break

    logger.info(f"\n{'=' * 80}")
    logger.info("TRAINING COMPLETED!")
    logger.info(f"{'=' * 80}")
    logger.info(f"  Total Epochs: {epoch + 1}/{config.epochs}")
    logger.info(f"  Best Validation Loss: {best_val_loss:.6f}")
    logger.info(f"  Model saved to: {config.save_path}")
    logger.info(f"{'=' * 80}")

    # Load best model
    model.load_state_dict(torch.load(config.save_path, map_location=device))

    return model


def evaluate_model(
    model: SiameseNetwork,
    test_dir: str,
    device: Optional[torch.device] = None,
    batch_size: int = 32
) -> Dict[str, float]:
    """
    Evaluate model on test set

    Args:
        model: Trained model
        test_dir: Path to test data
        device: Device
        batch_size: Batch size

    Returns:
        Dictionary with evaluation metrics
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = model.to(device)
    model.eval()

    test_dataset = SignaturePairDataset(test_dir)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    correct = 0
    total = 0
    true_positives = 0
    false_positives = 0
    true_negatives = 0
    false_negatives = 0

    with torch.no_grad():
        for img1, img2, labels in test_loader:
            img1 = img1.to(device)
            img2 = img2.to(device)
            labels = labels.to(device)

            emb1, emb2, distance = model(img1, img2)
            predictions = (distance < 0.5).float()

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            # Calculate confusion matrix elements
            true_positives += ((predictions == 1) & (labels == 1)).sum().item()
            false_positives += ((predictions == 1) & (labels == 0)).sum().item()
            true_negatives += ((predictions == 0) & (labels == 0)).sum().item()
            false_negatives += ((predictions == 0) & (labels == 1)).sum().item()

    accuracy = correct / total if total > 0 else 0.0
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # False Acceptance Rate and False Rejection Rate
    far = false_positives / (false_positives + true_negatives) if (false_positives + true_negatives) > 0 else 0.0
    frr = false_negatives / (false_negatives + true_positives) if (false_negatives + true_positives) > 0 else 0.0

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'false_acceptance_rate': far,
        'false_rejection_rate': frr
    }

