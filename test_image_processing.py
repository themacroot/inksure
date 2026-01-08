"""
Test script to visualize image processing pipeline step-by-step
Shows exactly what happens to signature images during loading and preprocessing
"""
import torch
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


def visualize_image_at_step(img, title, subplot_pos, is_tensor=False):
    """
    Helper function to visualize an image at a specific processing step

    Args:
        img: Image data (PIL, numpy array, or torch tensor)
        title: Title for the subplot
        subplot_pos: Subplot position (e.g., 231 for 2x3 grid, position 1)
        is_tensor: Whether the input is a torch tensor
    """
    plt.subplot(subplot_pos)

    if is_tensor:
        # Convert tensor to numpy for visualization
        if img.dim() == 3:  # [C, H, W]
            img_np = img.squeeze(0).cpu().numpy()  # Remove channel dimension
        else:
            img_np = img.cpu().numpy()
    elif isinstance(img, np.ndarray):
        img_np = img
    else:  # PIL Image
        img_np = np.array(img)

    plt.imshow(img_np, cmap='gray')
    plt.title(f"{title}\nShape: {img_np.shape}")
    plt.axis('off')

    # Add statistics
    if isinstance(img_np, np.ndarray):
        stats = f"Min: {img_np.min():.3f}, Max: {img_np.max():.3f}\nMean: {img_np.mean():.3f}, Std: {img_np.std():.3f}"
        plt.xlabel(stats, fontsize=8)


def test_single_pair_processing(data_dir: str, output_dir: str = "logs/image_processing_debug"):
    """
    Test the processing of a single signature pair and visualize each step

    Args:
        data_dir: Path to dataset (e.g., 'data/signatures/train')
        output_dir: Directory to save visualization outputs
    """
    logger.info("=" * 80)
    logger.info("IMAGE PROCESSING PIPELINE TEST")
    logger.info("=" * 80)

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    data_path = Path(data_dir)

    # Find first person directory with both genuine and forged signatures
    person_dirs = list(data_path.glob("person_*"))
    if not person_dirs:
        logger.error(f"No person_* directories found in {data_dir}")
        logger.info(f"Available files/dirs: {list(data_path.iterdir())[:10]}")
        return

    logger.info(f"Found {len(person_dirs)} person directories")

    # Find a directory with both genuine and forged signatures
    test_person_dir = None
    for person_dir in person_dirs:
        genuine_files = list(person_dir.glob("genuine_*.png"))
        forged_files = list(person_dir.glob("forged_*.png"))

        if len(genuine_files) >= 2 and len(forged_files) >= 1:
            test_person_dir = person_dir
            logger.info(f"Using test directory: {person_dir.name}")
            logger.info(f"  - Genuine signatures: {len(genuine_files)}")
            logger.info(f"  - Forged signatures: {len(forged_files)}")
            break

    if not test_person_dir:
        logger.error("Could not find a person directory with at least 2 genuine and 1 forged signature")
        return

    # Get image paths
    genuine_files = list(test_person_dir.glob("genuine_*.png"))
    forged_files = list(test_person_dir.glob("forged_*.png"))

    # Test Case 1: Genuine-Genuine pair (similar, label=1)
    logger.info("\n" + "=" * 80)
    logger.info("TEST CASE 1: GENUINE-GENUINE PAIR (Similar, Label=1)")
    logger.info("=" * 80)

    img1_path = genuine_files[0]
    img2_path = genuine_files[1]

    logger.info(f"Image 1: {img1_path}")
    logger.info(f"Image 2: {img2_path}")

    test_pair_processing(img1_path, img2_path, label=1, case_name="genuine_genuine", output_path=output_path)

    # Test Case 2: Genuine-Forged pair (dissimilar, label=0)
    logger.info("\n" + "=" * 80)
    logger.info("TEST CASE 2: GENUINE-FORGED PAIR (Dissimilar, Label=0)")
    logger.info("=" * 80)

    img1_path = genuine_files[0]
    img2_path = forged_files[0]

    logger.info(f"Image 1 (Genuine): {img1_path}")
    logger.info(f"Image 2 (Forged): {img2_path}")

    test_pair_processing(img1_path, img2_path, label=0, case_name="genuine_forged", output_path=output_path)

    # Test Case 3: Load from dataset
    logger.info("\n" + "=" * 80)
    logger.info("TEST CASE 3: LOADING FROM DATASET CLASS")
    logger.info("=" * 80)

    test_dataset_loading(data_dir, output_path)

    logger.info("\n" + "=" * 80)
    logger.info(f"✓ All visualizations saved to: {output_path}")
    logger.info("=" * 80)


def test_pair_processing(img1_path: Path, img2_path: Path, label: int, case_name: str, output_path: Path):
    """
    Process a pair of images step-by-step and visualize each stage
    """
    fig = plt.figure(figsize=(20, 12))

    # === IMAGE 1 PROCESSING ===
    logger.info(f"\nProcessing Image 1: {img1_path.name}")

    # Step 1: Load original image
    logger.info("  Step 1: Loading original image...")
    img1_original = Image.open(img1_path)
    logger.info(f"    - Mode: {img1_original.mode}")
    logger.info(f"    - Size: {img1_original.size} (width, height)")
    visualize_image_at_step(img1_original, "1. Original Image", 241)

    # Step 2: Convert to grayscale
    logger.info("  Step 2: Converting to grayscale...")
    img1_gray = img1_original.convert('L')
    logger.info(f"    - Mode: {img1_gray.mode}")
    logger.info(f"    - Size: {img1_gray.size}")
    visualize_image_at_step(img1_gray, "2. Grayscale", 242)

    # Step 3: Resize to 155×220 (SigNet paper spec)
    logger.info("  Step 3: Resizing to 155×220 (height×width)...")
    img1_resized = img1_gray.resize((220, 155))  # PIL: (width, height)
    logger.info(f"    - Size: {img1_resized.size} (width, height)")
    visualize_image_at_step(img1_resized, "3. Resized (220×155)", 243)

    # Step 4: Convert to numpy and normalize
    logger.info("  Step 4: Converting to numpy and normalizing...")
    img1_np = np.array(img1_resized).astype(np.float32) / 255.0
    logger.info(f"    - Shape: {img1_np.shape} (height, width)")
    logger.info(f"    - Dtype: {img1_np.dtype}")
    logger.info(f"    - Range: [{img1_np.min():.3f}, {img1_np.max():.3f}]")
    logger.info(f"    - Mean: {img1_np.mean():.3f}, Std: {img1_np.std():.3f}")
    visualize_image_at_step(img1_np, "4. Normalized [0,1]", 244)

    # === IMAGE 2 PROCESSING ===
    logger.info(f"\nProcessing Image 2: {img2_path.name}")

    # Step 1: Load original image
    logger.info("  Step 1: Loading original image...")
    img2_original = Image.open(img2_path)
    logger.info(f"    - Mode: {img2_original.mode}")
    logger.info(f"    - Size: {img2_original.size} (width, height)")
    visualize_image_at_step(img2_original, "1. Original Image", 245)

    # Step 2: Convert to grayscale
    logger.info("  Step 2: Converting to grayscale...")
    img2_gray = img2_original.convert('L')
    logger.info(f"    - Mode: {img2_gray.mode}")
    logger.info(f"    - Size: {img2_gray.size}")
    visualize_image_at_step(img2_gray, "2. Grayscale", 246)

    # Step 3: Resize to 155×220 (SigNet paper spec)
    logger.info("  Step 3: Resizing to 155×220 (height×width)...")
    img2_resized = img2_gray.resize((220, 155))  # PIL: (width, height)
    logger.info(f"    - Size: {img2_resized.size} (width, height)")
    visualize_image_at_step(img2_resized, "3. Resized (220×155)", 247)

    # Step 4: Convert to numpy and normalize
    logger.info("  Step 4: Converting to numpy and normalizing...")
    img2_np = np.array(img2_resized).astype(np.float32) / 255.0
    logger.info(f"    - Shape: {img2_np.shape} (height, width)")
    logger.info(f"    - Dtype: {img2_np.dtype}")
    logger.info(f"    - Range: [{img2_np.min():.3f}, {img2_np.max():.3f}]")
    logger.info(f"    - Mean: {img2_np.mean():.3f}, Std: {img2_np.std():.3f}")
    visualize_image_at_step(img2_np, "4. Normalized [0,1]", 248)

    # Step 5: Convert to tensor
    logger.info("\nStep 5: Converting to PyTorch tensors...")
    img1_tensor = torch.from_numpy(img1_np).unsqueeze(0)  # Add channel dimension
    img2_tensor = torch.from_numpy(img2_np).unsqueeze(0)
    label_tensor = torch.tensor(label, dtype=torch.float32)

    logger.info(f"  Image 1 Tensor:")
    logger.info(f"    - Shape: {img1_tensor.shape} (C×H×W)")
    logger.info(f"    - Dtype: {img1_tensor.dtype}")
    logger.info(f"    - Device: {img1_tensor.device}")

    logger.info(f"  Image 2 Tensor:")
    logger.info(f"    - Shape: {img2_tensor.shape} (C×H×W)")
    logger.info(f"    - Dtype: {img2_tensor.dtype}")
    logger.info(f"    - Device: {img2_tensor.device}")

    logger.info(f"  Label: {label_tensor.item()} ({'Similar' if label == 1 else 'Dissimilar'})")

    plt.suptitle(f"Image Processing Pipeline - {case_name.replace('_', '-').title()}\nLabel: {label} ({'Similar' if label == 1 else 'Dissimilar'})",
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    output_file = output_path / f"{case_name}_processing.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"✓ Saved visualization: {output_file}")


def test_dataset_loading(data_dir: str, output_path: Path):
    """
    Test loading data through the SignaturePairDataset class
    """
    logger.info("Loading dataset...")
    dataset = SignaturePairDataset(data_dir)

    if len(dataset) == 0:
        logger.error("Dataset is empty!")
        return

    logger.info(f"Dataset size: {len(dataset)} pairs")

    # Test first few samples
    num_samples = min(3, len(dataset))

    for idx in range(num_samples):
        logger.info(f"\n--- Sample {idx} ---")
        img1, img2, label = dataset[idx]

        logger.info(f"Image 1 shape: {img1.shape}")
        logger.info(f"Image 2 shape: {img2.shape}")
        logger.info(f"Label: {label.item()} ({'Similar' if label.item() == 1 else 'Dissimilar'})")
        logger.info(f"Image 1 range: [{img1.min():.3f}, {img1.max():.3f}]")
        logger.info(f"Image 2 range: [{img2.min():.3f}, {img2.max():.3f}]")

        # Visualize
        fig = plt.figure(figsize=(12, 5))

        visualize_image_at_step(img1, "Image 1 (from Dataset)", 121, is_tensor=True)
        visualize_image_at_step(img2, "Image 2 (from Dataset)", 122, is_tensor=True)

        label_text = "Similar (Label=1)" if label.item() == 1 else "Dissimilar (Label=0)"
        plt.suptitle(f"Dataset Sample {idx} - {label_text}", fontsize=14, fontweight='bold')
        plt.tight_layout()

        output_file = output_path / f"dataset_sample_{idx}.png"
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()

        logger.info(f"✓ Saved: {output_file}")


def test_batch_loading(data_dir: str, batch_size: int = 4):
    """
    Test loading a batch through DataLoader to verify batching works correctly
    """
    from torch.utils.data import DataLoader

    logger.info("\n" + "=" * 80)
    logger.info("TEST CASE 4: BATCH LOADING VIA DATALOADER")
    logger.info("=" * 80)

    logger.info(f"Creating DataLoader with batch_size={batch_size}...")
    dataset = SignaturePairDataset(data_dir)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # Get first batch
    img1_batch, img2_batch, label_batch = next(iter(dataloader))

    logger.info(f"\nBatch loaded:")
    logger.info(f"  Image 1 batch shape: {img1_batch.shape} (B×C×H×W)")
    logger.info(f"  Image 2 batch shape: {img2_batch.shape} (B×C×H×W)")
    logger.info(f"  Label batch shape: {label_batch.shape}")
    logger.info(f"  Labels: {label_batch.tolist()}")
    logger.info(f"  Image 1 batch range: [{img1_batch.min():.3f}, {img1_batch.max():.3f}]")
    logger.info(f"  Image 2 batch range: [{img2_batch.min():.3f}, {img2_batch.max():.3f}]")

    # Check for any NaN or Inf values
    if torch.isnan(img1_batch).any() or torch.isnan(img2_batch).any():
        logger.error("⚠️  NaN values detected in batch!")
    else:
        logger.info("✓ No NaN values in batch")

    if torch.isinf(img1_batch).any() or torch.isinf(img2_batch).any():
        logger.error("⚠️  Inf values detected in batch!")
    else:
        logger.info("✓ No Inf values in batch")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test and visualize image processing pipeline")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/signatures/train",
        help="Path to dataset directory"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="logs/image_processing_debug",
        help="Directory to save visualization outputs"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size for batch loading test"
    )

    args = parser.parse_args()

    # Run all tests
    logger.info("Starting image processing pipeline tests...")

    # Test 1-3: Single pair processing and dataset loading
    test_single_pair_processing(args.data_dir, args.output_dir)

    # Test 4: Batch loading
    test_batch_loading(args.data_dir, args.batch_size)

    logger.info("\n" + "=" * 80)
    logger.info("✓ ALL TESTS COMPLETED")
    logger.info(f"✓ Visualizations saved to: {args.output_dir}")
    logger.info("=" * 80)

