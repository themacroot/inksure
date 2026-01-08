#!/usr/bin/env python3
"""
Quick training script for SigNet model
Trains on available data in data/signatures/
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from train_model import train_model

def main():
    print("="*70)
    print("SIGNET MODEL TRAINING")
    print("="*70)

    # Check if data exists
    train_path = Path("data/signatures/train")
    val_path = Path("data/signatures/val")

    if not train_path.exists():
        print(f"\n❌ Training data not found at: {train_path}")
        print("Please organize your data first.")
        return

    print(f"\n✓ Training data found at: {train_path}")
    print(f"✓ Validation data found at: {val_path}")

    # Count samples
    train_files = list(train_path.glob("**/*.png"))
    val_files = list(val_path.glob("**/*.png"))
    print(f"\nTraining samples: {len(train_files)}")
    print(f"Validation samples: {len(val_files)}")

    # Training configuration
    config = {
        "dataset_path": "data/signatures/train",
        "val_dataset_path": "data/signatures/val",
        "epochs": 30,  # Start with 30 epochs
        "batch_size": 16,
        "learning_rate": 0.0001,
        "save_path": "models/weights/signet_trained.pth"
    }

    print("\n" + "="*70)
    print("TRAINING CONFIGURATION")
    print("="*70)
    for key, value in config.items():
        print(f"{key:20s}: {value}")

    print("\n" + "="*70)
    print("Starting training... This will take some time.")
    print("="*70 + "\n")

    try:
        trained_model = train_model(
            dataset_path=config["dataset_path"],
            epochs=config["epochs"],
            batch_size=config["batch_size"],
            learning_rate=config["learning_rate"],
            save_path=config["save_path"]
        )

        print("\n" + "="*70)
        print("✅ TRAINING COMPLETED SUCCESSFULLY!")
        print("="*70)
        print(f"\nModel saved to: {config['save_path']}")
        print("\nNext steps:")
        print("1. Test the model: python3 test_verification_diagnosis.py")
        print("2. Restart the API: uvicorn main:app --reload")
        print("3. The verification should now work correctly!")

    except Exception as e:
        print("\n" + "="*70)
        print("❌ TRAINING FAILED")
        print("="*70)
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0

if __name__ == "__main__":
    exit(main())

