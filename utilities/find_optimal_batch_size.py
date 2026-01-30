#!/usr/bin/env python3
"""
Find Optimal Batch Size for Your GPU
Automatically tests different batch sizes to find the maximum that fits in GPU memory
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import sys
from pathlib import Path
from loguru import logger

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from inksure.core.siamese_network import SiameseNetwork, ContrastiveLoss


def test_batch_size(batch_size: int, input_size=(155, 220), num_iterations=10) -> tuple[bool, float]:
    """
    Test if a batch size fits in GPU memory

    Args:
        batch_size: Batch size to test
        input_size: Input image size (H, W)
        num_iterations: Number of iterations to test

    Returns:
        Tuple of (success, peak_memory_gb)
    """
    try:
        device = torch.device('cuda')

        # Clear GPU memory
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # Create model
        model = SiameseNetwork(embedding_dim=128, dropout=0.3, input_size=input_size)
        model = model.to(device)
        model.train()

        # Create dummy data
        criterion = ContrastiveLoss(margin=1.0)
        optimizer = torch.optim.RMSprop(model.parameters(), lr=1e-4)
        scaler = torch.cuda.amp.GradScaler()

        # Run a few iterations
        for i in range(num_iterations):
            # Generate random data
            img1 = torch.randn(batch_size, 1, input_size[0], input_size[1], device=device)
            img2 = torch.randn(batch_size, 1, input_size[0], input_size[1], device=device)
            labels = torch.randint(0, 2, (batch_size,), device=device).float()

            optimizer.zero_grad()

            # Forward pass with mixed precision
            with torch.cuda.amp.autocast():
                emb1, emb2, distance = model(img1, img2)
                loss = criterion(emb1, emb2, labels)

            # Backward pass
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        # Get peak memory usage
        peak_memory = torch.cuda.max_memory_allocated() / 1e9

        # Cleanup
        del model, optimizer, scaler, criterion
        torch.cuda.empty_cache()

        return True, peak_memory

    except RuntimeError as e:
        if "out of memory" in str(e):
            torch.cuda.empty_cache()
            return False, 0.0
        else:
            raise e


def find_optimal_batch_size(
    input_size=(155, 220),
    start_batch_size=128,
    max_batch_size=4096,
    safety_margin=0.9  # Use 90% of max to leave headroom
):
    """
    Binary search to find optimal batch size

    Args:
        input_size: Input image size (H, W)
        start_batch_size: Starting batch size
        max_batch_size: Maximum batch size to test
        safety_margin: Safety margin (0.9 = use 90% of max)

    Returns:
        Optimal batch size
    """
    if not torch.cuda.is_available():
        logger.error("CUDA not available!")
        return None

    device = torch.device('cuda')
    total_memory = torch.cuda.get_device_properties(0).total_memory / 1e9

    logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    logger.info(f"Total GPU Memory: {total_memory:.2f} GB")
    logger.info(f"Input size: {input_size}")
    logger.info("")

    # Binary search for optimal batch size
    low = start_batch_size
    high = max_batch_size
    best_batch_size = start_batch_size
    best_memory = 0.0

    logger.info("Testing batch sizes...")
    tested_sizes = []

    while low <= high:
        mid = (low + high) // 2
        # Round to nearest multiple of 32 for better GPU efficiency
        mid = ((mid + 31) // 32) * 32

        if mid in tested_sizes:
            break
        tested_sizes.append(mid)

        logger.info(f"  Testing batch_size={mid}...", end=" ")
        success, peak_memory = test_batch_size(mid, input_size)

        if success:
            logger.info(f"✓ Success! Peak memory: {peak_memory:.2f} GB ({peak_memory/total_memory*100:.1f}%)")
            if peak_memory > best_memory:
                best_batch_size = mid
                best_memory = peak_memory
            low = mid + 32  # Try larger
        else:
            logger.info(f"✗ Out of memory")
            high = mid - 32  # Try smaller

    # Apply safety margin
    optimal_batch_size = int(best_batch_size * safety_margin)
    optimal_batch_size = ((optimal_batch_size + 31) // 32) * 32  # Round to 32

    logger.info("")
    logger.info("=" * 70)
    logger.info("RESULTS")
    logger.info("=" * 70)
    logger.info(f"Maximum batch size that fits: {best_batch_size}")
    logger.info(f"Peak memory usage: {best_memory:.2f} GB ({best_memory/total_memory*100:.1f}% of {total_memory:.2f} GB)")
    logger.info(f"Recommended batch size (with {int((1-safety_margin)*100)}% safety margin): {optimal_batch_size}")
    logger.info("")
    logger.info("Update your config/config.yaml:")
    logger.info(f"  training:")
    logger.info(f"    batch_size: {optimal_batch_size}")
    logger.info("")

    return optimal_batch_size


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Find optimal batch size for your GPU"
    )
    parser.add_argument(
        "--input-height",
        type=int,
        default=155,
        help="Input image height (default: 155)"
    )
    parser.add_argument(
        "--input-width",
        type=int,
        default=220,
        help="Input image width (default: 220)"
    )
    parser.add_argument(
        "--start-batch-size",
        type=int,
        default=128,
        help="Starting batch size (default: 128)"
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=4096,
        help="Maximum batch size to test (default: 4096)"
    )
    parser.add_argument(
        "--safety-margin",
        type=float,
        default=0.9,
        help="Safety margin (default: 0.9 = use 90%% of max)"
    )

    args = parser.parse_args()

    print("=" * 70)
    print("InkSure - Find Optimal Batch Size")
    print("=" * 70)
    print("")

    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available!")
        print("Make sure you have:")
        print("  1. NVIDIA GPU with CUDA support")
        print("  2. PyTorch installed with CUDA support")
        print("  3. Proper CUDA drivers installed")
        return 1

    optimal_batch_size = find_optimal_batch_size(
        input_size=(args.input_height, args.input_width),
        start_batch_size=args.start_batch_size,
        max_batch_size=args.max_batch_size,
        safety_margin=args.safety_margin
    )

    if optimal_batch_size:
        print("=" * 70)
        print("Next Steps:")
        print("=" * 70)
        print("1. Update config/config.yaml with the recommended batch_size")
        print("2. Consider also increasing num_workers (e.g., 12-16)")
        print("3. Start training: python train.py")
        print("")

        return 0
    else:
        return 1


if __name__ == "__main__":
    sys.exit(main())

