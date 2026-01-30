#!/usr/bin/env python3
"""
Test that background normalization removes bias between genuine and forged images.
Run this before and after applying preprocessing to see the effect.
"""

import numpy as np
from pathlib import Path
from PIL import Image
import cv2
import sys
sys.path.insert(0, str(Path(__file__).parent))

from inksure.core.preprocessing import SignaturePreprocessor


def analyze_after_preprocessing():
    """Analyze background statistics after applying preprocessing with background normalization"""

    data_path = Path("data/signatures/train")

    preprocessor = SignaturePreprocessor(
        target_size=(155, 220),
        resize=True,
        grayscale=True,
        normalize=False,  # Don't normalize to [0,1] for this analysis
        denoise=True,
        binarize=False,
        contrast_enhance=False,
        remove_borders=True,
        normalize_background=True  # This is what we're testing
    )

    persons = list(data_path.iterdir())[:10]  # Sample 10 persons

    genuine_bg_means = []
    forged_bg_means = []
    genuine_bg_stds = []
    forged_bg_stds = []

    print("=" * 80)
    print("TESTING BACKGROUND NORMALIZATION EFFECT")
    print("=" * 80)

    for person_dir in persons:
        if not person_dir.is_dir():
            continue

        genuine_files = list(person_dir.glob("genuine_*.png"))[:3]
        forged_files = list(person_dir.glob("forged_*.png"))[:3]

        for gf in genuine_files:
            try:
                # Load and preprocess
                img = np.array(Image.open(gf).convert('L'))
                processed = preprocessor.preprocess(img)

                # Convert back to 0-255 for analysis
                if processed.max() <= 1.0:
                    processed = (processed * 255).astype(np.uint8)

                # Get background pixels (bright pixels)
                _, binary = cv2.threshold(processed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                bg_pixels = processed[binary > 127]

                if len(bg_pixels) > 0:
                    genuine_bg_means.append(np.mean(bg_pixels))
                    genuine_bg_stds.append(np.std(bg_pixels))
            except Exception as e:
                print(f"Error processing {gf}: {e}")

        for ff in forged_files:
            try:
                img = np.array(Image.open(ff).convert('L'))
                processed = preprocessor.preprocess(img)

                if processed.max() <= 1.0:
                    processed = (processed * 255).astype(np.uint8)

                _, binary = cv2.threshold(processed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                bg_pixels = processed[binary > 127]

                if len(bg_pixels) > 0:
                    forged_bg_means.append(np.mean(bg_pixels))
                    forged_bg_stds.append(np.std(bg_pixels))
            except Exception as e:
                print(f"Error processing {ff}: {e}")

    print(f"\nAnalyzed {len(genuine_bg_means)} genuine and {len(forged_bg_means)} forged images")

    print("\n" + "-" * 80)
    print("AFTER BACKGROUND NORMALIZATION:")
    print("-" * 80)

    g_mean = np.mean(genuine_bg_means)
    g_std = np.mean(genuine_bg_stds)
    f_mean = np.mean(forged_bg_means)
    f_std = np.mean(forged_bg_stds)

    print(f"Genuine background: mean={g_mean:.2f}, std={g_std:.2f}")
    print(f"Forged background:  mean={f_mean:.2f}, std={f_std:.2f}")
    print(f"Difference in mean: {abs(g_mean - f_mean):.2f}")

    if abs(g_mean - f_mean) < 5:
        print("\n✅ SUCCESS! Background normalization removed the bias.")
        print("   Both genuine and forged images now have similar backgrounds.")
    else:
        print("\n⚠️  Still some difference. May need to adjust normalization parameters.")

    # Also test WITHOUT background normalization for comparison
    print("\n" + "-" * 80)
    print("WITHOUT BACKGROUND NORMALIZATION (for comparison):")
    print("-" * 80)

    preprocessor_no_norm = SignaturePreprocessor(
        target_size=(155, 220),
        resize=True,
        grayscale=True,
        normalize=False,
        denoise=True,
        binarize=False,
        contrast_enhance=False,
        remove_borders=True,
        normalize_background=True  # DISABLED
    )

    genuine_bg_means_raw = []
    forged_bg_means_raw = []

    for person_dir in persons[:5]:
        if not person_dir.is_dir():
            continue

        genuine_files = list(person_dir.glob("genuine_*.png"))[:2]
        forged_files = list(person_dir.glob("forged_*.png"))[:2]

        for gf in genuine_files:
            try:
                img = np.array(Image.open(gf).convert('L'))
                processed = preprocessor_no_norm.preprocess(img)
                if processed.max() <= 1.0:
                    processed = (processed * 255).astype(np.uint8)
                _, binary = cv2.threshold(processed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                bg_pixels = processed[binary > 127]
                if len(bg_pixels) > 0:
                    genuine_bg_means_raw.append(np.mean(bg_pixels))
            except:
                pass

        for ff in forged_files:
            try:
                img = np.array(Image.open(ff).convert('L'))
                processed = preprocessor_no_norm.preprocess(img)
                if processed.max() <= 1.0:
                    processed = (processed * 255).astype(np.uint8)
                _, binary = cv2.threshold(processed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                bg_pixels = processed[binary > 127]
                if len(bg_pixels) > 0:
                    forged_bg_means_raw.append(np.mean(bg_pixels))
            except:
                pass

    print(f"Genuine background: mean={np.mean(genuine_bg_means_raw):.2f}")
    print(f"Forged background:  mean={np.mean(forged_bg_means_raw):.2f}")
    print(f"Difference in mean: {abs(np.mean(genuine_bg_means_raw) - np.mean(forged_bg_means_raw)):.2f}")

    print("\n" + "=" * 80)
    print("RECOMMENDATION:")
    print("=" * 80)
    print("""
Now that background normalization is in place, you should:

1. RE-TRAIN the model with the updated preprocessing:
   python train.py --epochs 50 --batch-size 32

2. After training, test on your new dataset to verify improved generalization

3. If the new dataset still has issues, you may need to:
   - Include samples from that dataset in training (domain adaptation)
   - Adjust the background normalization parameters
   - Use data augmentation to add more variety
""")


if __name__ == "__main__":
    analyze_after_preprocessing()

