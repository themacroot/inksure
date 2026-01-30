#!/usr/bin/env python3
"""
Quick utility to check DaGAM configuration and weights
Helps diagnose issues with model loading
"""
import sys
from pathlib import Path
import yaml
import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

def check_dagam_configuration():
    """Check DaGAM configuration and provide recommendations"""

    print("=" * 70)
    print("DaGAM Configuration Checker")
    print("=" * 70)

    # Check config file
    config_path = Path("config/config.yaml")
    if not config_path.exists():
        print("❌ Config file not found: config/config.yaml")
        return

    print(f"✓ Config file found: {config_path}")

    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Check model configuration
    print("\n" + "=" * 70)
    print("Model Configuration")
    print("=" * 70)

    model_config = config.get('model', {})

    print(f"Default model type: {model_config.get('type', 'not set')}")
    print(f"DaGAM size: {model_config.get('dagam_size', 'not set')}")
    print(f"Embedding dim: {model_config.get('embedding_dim', 'not set')}")
    print(f"Dropout: {model_config.get('dropout', 'not set')}")

    # Check DaGAM classifier path
    print("\n" + "=" * 70)
    print("DaGAM Classifier Weights")
    print("=" * 70)

    classifier_path = model_config.get('dagam_classifier_path', 'weights/dagam_classifier.pth')
    classifier_file = Path(classifier_path)

    print(f"Configured path: {classifier_path}")

    if classifier_file.exists():
        print(f"✓ Weight file exists")

        # Check file size
        file_size_mb = classifier_file.stat().st_size / (1024 * 1024)
        print(f"  File size: {file_size_mb:.2f} MB")

        # Try to load checkpoint
        try:
            checkpoint = torch.load(classifier_file, map_location='cpu', weights_only=False)
            print("✓ Checkpoint is loadable")

            # Check metadata
            if isinstance(checkpoint, dict):
                if 'model_size' in checkpoint:
                    print(f"  Model size in checkpoint: {checkpoint['model_size']}")
                    config_size = model_config.get('dagam_size', 'unknown')
                    if checkpoint['model_size'] != config_size:
                        print(f"  ⚠️  WARNING: Config has '{config_size}' but checkpoint has '{checkpoint['model_size']}'")
                        print(f"     Update config.yaml to match checkpoint!")
                    else:
                        print(f"  ✓ Model size matches config")

                if 'epoch' in checkpoint:
                    print(f"  Trained epochs: {checkpoint['epoch']}")

                if 'val_f1' in checkpoint:
                    print(f"  Validation F1: {checkpoint['val_f1']:.4f}")

                if 'val_accuracy' in checkpoint:
                    print(f"  Validation accuracy: {checkpoint['val_accuracy']:.4f}")

        except Exception as e:
            print(f"❌ Error loading checkpoint: {e}")

    else:
        print(f"❌ Weight file not found!")
        print(f"\nTo train DaGAM classifier:")
        print(f"  python train_dagam_classifier.py \\")
        print(f"    --model-size {model_config.get('dagam_size', 'base')} \\")
        print(f"    --save-path {classifier_path}")

    # Check DaGAM Siamese path
    print("\n" + "=" * 70)
    print("DaGAM Siamese Weights (Optional)")
    print("=" * 70)

    dagam_path = model_config.get('dagam_weights_path', 'weights/signet_dagam.pth')
    dagam_file = Path(dagam_path)

    print(f"Configured path: {dagam_path}")

    if dagam_file.exists():
        file_size_mb = dagam_file.stat().st_size / (1024 * 1024)
        print(f"✓ Weight file exists ({file_size_mb:.2f} MB)")
    else:
        print(f"ℹ️  Siamese weights not found (optional for classifier mode)")

    # Check other model weights
    print("\n" + "=" * 70)
    print("Other Available Models")
    print("=" * 70)

    other_models = {
        'Fixed SigNet': model_config.get('weights_path', 'weights/signet_paper_trained.pth'),
        'FCN': model_config.get('fcn_weights_path', 'weights/signet_fcn_256.pth'),
        'ConvNeXt': model_config.get('convnext_weights_path', 'weights/signet_convnext.pth')
    }

    for name, path in other_models.items():
        if Path(path).exists():
            size_mb = Path(path).stat().st_size / (1024 * 1024)
            print(f"✓ {name}: {path} ({size_mb:.2f} MB)")
        else:
            print(f"  {name}: {path} (not found)")

    # Recommendations
    print("\n" + "=" * 70)
    print("Recommendations")
    print("=" * 70)

    if not classifier_file.exists():
        print("\n⚠️  DaGAM Classifier weights not found!")
        print("   Action: Train the model before serving")
        print(f"   Command: python train_dagam_classifier.py --save-path {classifier_path}")
    else:
        print("\n✓ Configuration looks good!")
        print("  You can start the server with: python run_server.py")

    print("\n" + "=" * 70)
    print("Quick Reference")
    print("=" * 70)
    print("\nTo train DaGAM classifier:")
    print("  python train_dagam_classifier.py --model-size base --epochs 100")
    print("\nTo start server:")
    print("  python run_server.py")
    print("\nTo test API:")
    print("  curl http://localhost:8000/api/v1/health")
    print("\nFor more help:")
    print("  See docs/DAGAM_SERVING_GUIDE.md")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    try:
        check_dagam_configuration()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

