#!/usr/bin/env python3
"""
InkSure - Model Training Entry Point
Trains the SigNet Siamese Network on signature data
"""
import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from inksure.config import Settings, TrainingConfig
from inksure.training.trainer import train_model, evaluate_model
from inksure.training.data_organizer import organize_dataset
from loguru import logger


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Train SigNet model for signature verification"
    )
    parser.add_argument(
        "--config", "-c",
        default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--train-dir",
        default=None,
        help="Override training data directory"
    )
    parser.add_argument(
        "--val-dir",
        default=None,
        help="Override validation data directory"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of epochs"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Override learning rate"
    )
    parser.add_argument(
        "--save-path",
        default=None,
        help="Override model save path"
    )
    parser.add_argument(
        "--model-type",
        type=str,
        choices=["fixed", "fcn", "convnext", "signet_cnn", "signet_fcn"],
        default=None,
        help="Model type: 'fixed'/'signet_cnn' (requires resize to 155x220), 'fcn'/'signet_fcn' (any input size), 'convnext' (modern CNN). For DaGAM classifier, use train_dagam_classifier.py instead."
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=None,
        choices=[64, 128, 256, 512],
        help="Embedding dimension (default: 128). Higher = more capacity but needs more data"
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Number of data loading workers (default: 4). Use 12-16 for high-end CPUs"
    )
    parser.add_argument(
        "--organize-data",
        action="store_true",
        help="Organize dataset before training (CEDAR format)"
    )
    parser.add_argument(
        "--source-dir",
        default="resources/signatures",
        help="Source directory for data organization"
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate model after training"
    )

    return parser.parse_args()


def main():
    """Main training entry point"""
    args = parse_args()

    print("=" * 70)
    print("InkSure - SigNet Model Training")
    print("=" * 70)

    # Load settings
    config_path = Path(args.config)
    if config_path.exists():
        settings = Settings.from_yaml(str(config_path))
        logger.info(f"Loaded configuration from: {config_path}")
    else:
        settings = Settings()
        logger.warning(f"Config file not found: {config_path}. Using defaults.")

    # Override settings from command line
    if args.train_dir:
        settings.training.train_data_path = args.train_dir
    if args.val_dir:
        settings.training.val_data_path = args.val_dir
    if args.epochs:
        settings.training.epochs = args.epochs
    if args.batch_size:
        settings.training.batch_size = args.batch_size
    if args.learning_rate:
        settings.training.learning_rate = args.learning_rate
    if args.save_path:
        settings.training.save_path = args.save_path
    if args.embedding_dim:
        settings.model.embedding_dim = args.embedding_dim
    if args.num_workers is not None:
        settings.training.num_workers = args.num_workers

    # Override model type if specified
    model_type = args.model_type if args.model_type else settings.model.type

    # Map signet_cnn/signet_fcn to their canonical names
    if model_type == "signet_cnn":
        model_type = "fixed"
    elif model_type == "signet_fcn":
        model_type = "fcn"

    # Organize data if requested
    if args.organize_data:
        print("\n" + "=" * 70)
        print("Organizing Dataset")
        print("=" * 70)

        organize_dataset(
            source_dir=args.source_dir,
            target_dir="data/signatures",
            dataset_type="cedar",
            train_split=0.8
        )

    # Check data exists
    train_path = Path(settings.training.train_data_path)
    val_path = Path(settings.training.val_data_path)

    if not train_path.exists():
        logger.error(f"Training data not found at: {train_path}")
        logger.info("Use --organize-data to organize your dataset first")
        return 1

    # Display configuration
    print("\n" + "=" * 70)
    print("Training Configuration")
    print("=" * 70)
    print(f"  Model type: {model_type} {'(fixed size, requires resize)' if model_type == 'fixed' else '(FCN, any input size)'}")
    print(f"  Embedding dim: {settings.model.embedding_dim}")
    print(f"  Train data: {settings.training.train_data_path}")
    print(f"  Val data: {settings.training.val_data_path}")
    print(f"  Epochs: {settings.training.epochs}")
    print(f"  Batch size: {settings.training.batch_size}")
    print(f"  Learning rate: {settings.training.learning_rate}")
    print(f"  Weight decay: {settings.training.weight_decay}")
    print(f"  Num workers: {settings.training.num_workers}")
    print(f"  Mixed precision: {settings.training.use_amp}")
    print(f"  Save path: {settings.training.save_path}")

    # Count samples
    train_files = list(train_path.glob("**/*.png"))
    val_files = list(val_path.glob("**/*.png")) if val_path.exists() else []
    print(f"\n  Training samples: {len(train_files)}")
    print(f"  Validation samples: {len(val_files)}")

    print("\n" + "=" * 70)
    print("Starting Training...")
    print("=" * 70 + "\n")

    try:
        # Train model
        model = train_model(
            train_dir=settings.training.train_data_path,
            val_dir=settings.training.val_data_path,
            settings=settings,
            model_type=model_type
        )

        print("\n" + "=" * 70)
        print("✅ Training Completed Successfully!")
        print("=" * 70)
        print(f"\nModel saved to: {settings.training.save_path}")

        # Evaluate if requested
        if args.evaluate and val_path.exists():
            print("\n" + "=" * 70)
            print("Evaluating Model")
            print("=" * 70)

            metrics = evaluate_model(model, str(val_path))

            print(f"\nEvaluation Results:")
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall: {metrics['recall']:.4f}")
            print(f"  F1 Score: {metrics['f1_score']:.4f}")
            print(f"  False Acceptance Rate: {metrics['false_acceptance_rate']:.4f}")
            print(f"  False Rejection Rate: {metrics['false_rejection_rate']:.4f}")

        print("\nNext steps:")
        print("1. Start the API server: python run_server.py")
        print("2. Test verification: curl -X POST http://localhost:8000/api/v1/verify-signature")

    except Exception as e:
        print("\n" + "=" * 70)
        print("❌ Training Failed")
        print("=" * 70)
        logger.exception(f"Error: {e}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

