#!/usr/bin/env python3
"""
Analyze Background Bias in Signature Dataset

This script analyzes whether the model might be learning to distinguish
genuine vs forged signatures based on background artifacts (like scanner noise)
rather than actual signature characteristics.

Issue: Genuine images have grainy/scanned backgrounds while forged images
have clean white backgrounds - this creates a shortcut for the model.
"""

import numpy as np
from pathlib import Path
from PIL import Image
import cv2
import matplotlib.pyplot as plt
from collections import defaultdict
import json


def analyze_image_background(img_array: np.ndarray) -> dict:
    """
    Analyze background characteristics of a signature image

    Returns metrics about the background texture/cleanliness
    """
    # Ensure grayscale
    if len(img_array.shape) == 3:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    # Find likely background pixels (bright pixels, assuming dark signature)
    # Use Otsu's threshold to separate signature from background
    _, binary = cv2.threshold(img_array, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Background mask (white regions in binary image)
    background_mask = binary > 127

    # Get background pixels
    background_pixels = img_array[background_mask]

    if len(background_pixels) == 0:
        return {"error": "No background pixels found"}

    # Calculate background statistics
    bg_mean = float(np.mean(background_pixels))
    bg_std = float(np.std(background_pixels))
    bg_min = float(np.min(background_pixels))
    bg_max = float(np.max(background_pixels))

    # Calculate texture/grain metrics
    # A clean white background would have std close to 0
    # A scanned/grainy background would have higher std

    # Local variance (texture measure)
    kernel_size = 5
    local_mean = cv2.blur(img_array.astype(np.float32), (kernel_size, kernel_size))
    local_sq_mean = cv2.blur((img_array.astype(np.float32))**2, (kernel_size, kernel_size))
    local_var = local_sq_mean - local_mean**2
    bg_local_variance = float(np.mean(local_var[background_mask]))

    # Gradient magnitude (edge/texture measure)
    sobelx = cv2.Sobel(img_array, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img_array, cv2.CV_64F, 0, 1, ksize=3)
    gradient_mag = np.sqrt(sobelx**2 + sobely**2)
    bg_gradient = float(np.mean(gradient_mag[background_mask]))

    # Histogram entropy (texture complexity)
    hist, _ = np.histogram(background_pixels, bins=256, range=(0, 255))
    hist = hist / hist.sum()  # Normalize
    hist = hist[hist > 0]  # Remove zeros for log
    entropy = float(-np.sum(hist * np.log2(hist)))

    # Check if background is "creamy" (off-white)
    is_pure_white = bg_mean > 250 and bg_std < 5
    is_creamy = bg_mean > 200 and bg_mean < 250
    has_grain = bg_std > 10 or bg_local_variance > 50

    return {
        "bg_mean": bg_mean,
        "bg_std": bg_std,
        "bg_min": bg_min,
        "bg_max": bg_max,
        "bg_local_variance": bg_local_variance,
        "bg_gradient": bg_gradient,
        "bg_entropy": entropy,
        "bg_pixel_count": int(np.sum(background_mask)),
        "is_pure_white": is_pure_white,
        "is_creamy": is_creamy,
        "has_grain": has_grain,
        "background_percentage": float(np.sum(background_mask) / background_mask.size * 100)
    }


def analyze_signature_strokes(img_array: np.ndarray) -> dict:
    """Analyze the signature stroke characteristics"""
    if len(img_array.shape) == 3:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    # Find signature pixels (dark pixels)
    _, binary = cv2.threshold(img_array, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    signature_pixels = img_array[binary > 127]

    if len(signature_pixels) == 0:
        return {"error": "No signature pixels found"}

    return {
        "stroke_mean": float(np.mean(signature_pixels)),
        "stroke_std": float(np.std(signature_pixels)),
        "stroke_min": float(np.min(signature_pixels)),
        "stroke_max": float(np.max(signature_pixels)),
        "stroke_pixel_count": int(len(signature_pixels)),
        "stroke_percentage": float(len(signature_pixels) / img_array.size * 100)
    }


def analyze_dataset(data_dir: str, sample_size: int = None):
    """
    Analyze the entire dataset for background bias
    """
    data_path = Path(data_dir)

    genuine_stats = []
    forged_stats = []

    persons = list(data_path.iterdir())
    print(f"Found {len(persons)} persons in dataset")

    for person_dir in persons:
        if not person_dir.is_dir():
            continue

        # Get genuine and forged files
        genuine_files = list(person_dir.glob("genuine_*.png")) + list(person_dir.glob("genuine_*.jpg"))
        forged_files = list(person_dir.glob("forged_*.png")) + list(person_dir.glob("forged_*.jpg"))

        if sample_size:
            genuine_files = genuine_files[:sample_size]
            forged_files = forged_files[:sample_size]

        for gf in genuine_files:
            try:
                img = np.array(Image.open(gf).convert('L'))
                bg_stats = analyze_image_background(img)
                stroke_stats = analyze_signature_strokes(img)
                bg_stats.update(stroke_stats)
                bg_stats["file"] = str(gf.name)
                bg_stats["person"] = person_dir.name
                genuine_stats.append(bg_stats)
            except Exception as e:
                print(f"Error processing {gf}: {e}")

        for ff in forged_files:
            try:
                img = np.array(Image.open(ff).convert('L'))
                bg_stats = analyze_image_background(img)
                stroke_stats = analyze_signature_strokes(img)
                bg_stats.update(stroke_stats)
                bg_stats["file"] = str(ff.name)
                bg_stats["person"] = person_dir.name
                forged_stats.append(bg_stats)
            except Exception as e:
                print(f"Error processing {ff}: {e}")

    return genuine_stats, forged_stats


def print_comparison(genuine_stats: list, forged_stats: list):
    """Print comparison of genuine vs forged background statistics"""
    print("\n" + "=" * 80)
    print("BACKGROUND BIAS ANALYSIS RESULTS")
    print("=" * 80)

    # Calculate aggregate statistics
    metrics = ["bg_mean", "bg_std", "bg_local_variance", "bg_gradient", "bg_entropy"]

    print("\n" + "-" * 80)
    print(f"{'Metric':<25} {'Genuine (mean±std)':<25} {'Forged (mean±std)':<25} {'Diff':<10}")
    print("-" * 80)

    significant_differences = []

    for metric in metrics:
        genuine_vals = [s[metric] for s in genuine_stats if metric in s and not isinstance(s.get(metric), str)]
        forged_vals = [s[metric] for s in forged_stats if metric in s and not isinstance(s.get(metric), str)]

        if genuine_vals and forged_vals:
            g_mean, g_std = np.mean(genuine_vals), np.std(genuine_vals)
            f_mean, f_std = np.mean(forged_vals), np.std(forged_vals)
            diff = abs(g_mean - f_mean)

            # Check if difference is significant (more than 1 std)
            pooled_std = np.sqrt((g_std**2 + f_std**2) / 2)
            is_significant = diff > pooled_std if pooled_std > 0 else diff > 0

            if is_significant:
                significant_differences.append(metric)

            marker = "⚠️" if is_significant else ""
            print(f"{metric:<25} {g_mean:>10.2f} ± {g_std:<10.2f} {f_mean:>10.2f} ± {f_std:<10.2f} {diff:>6.2f} {marker}")

    # Count pure white vs grainy backgrounds
    genuine_pure_white = sum(1 for s in genuine_stats if s.get("is_pure_white", False))
    genuine_creamy = sum(1 for s in genuine_stats if s.get("is_creamy", False))
    genuine_grain = sum(1 for s in genuine_stats if s.get("has_grain", False))

    forged_pure_white = sum(1 for s in forged_stats if s.get("is_pure_white", False))
    forged_creamy = sum(1 for s in forged_stats if s.get("is_creamy", False))
    forged_grain = sum(1 for s in forged_stats if s.get("has_grain", False))

    print("\n" + "-" * 80)
    print("BACKGROUND TYPE DISTRIBUTION")
    print("-" * 80)
    print(f"{'Type':<25} {'Genuine':<25} {'Forged':<25}")
    print("-" * 80)
    print(f"{'Pure White (>250)':<25} {genuine_pure_white:>6} ({100*genuine_pure_white/len(genuine_stats):>5.1f}%) {forged_pure_white:>10} ({100*forged_pure_white/len(forged_stats):>5.1f}%)")
    print(f"{'Creamy (200-250)':<25} {genuine_creamy:>6} ({100*genuine_creamy/len(genuine_stats):>5.1f}%) {forged_creamy:>10} ({100*forged_creamy/len(forged_stats):>5.1f}%)")
    print(f"{'Has Grain (std>10)':<25} {genuine_grain:>6} ({100*genuine_grain/len(genuine_stats):>5.1f}%) {forged_grain:>10} ({100*forged_grain/len(forged_stats):>5.1f}%)")

    # Summary and recommendations
    print("\n" + "=" * 80)
    print("DIAGNOSIS")
    print("=" * 80)

    if significant_differences:
        print(f"\n⚠️  BACKGROUND BIAS DETECTED!")
        print(f"   Significant differences found in: {', '.join(significant_differences)}")
        print()

        if "bg_mean" in significant_differences:
            g_mean = np.mean([s["bg_mean"] for s in genuine_stats])
            f_mean = np.mean([s["bg_mean"] for s in forged_stats])
            if g_mean < f_mean:
                print("   - Genuine images have DARKER backgrounds (likely scanned)")
                print("   - Forged images have WHITER backgrounds (likely digital/clean)")
            else:
                print("   - Forged images have DARKER backgrounds")
                print("   - Genuine images have WHITER backgrounds")

        if "bg_std" in significant_differences or "bg_local_variance" in significant_differences:
            g_std = np.mean([s["bg_std"] for s in genuine_stats])
            f_std = np.mean([s["bg_std"] for s in forged_stats])
            if g_std > f_std:
                print("   - Genuine images have MORE TEXTURE/GRAIN in background")
                print("   - Forged images have CLEANER backgrounds")
            else:
                print("   - Forged images have MORE TEXTURE/GRAIN")
                print("   - Genuine images have CLEANER backgrounds")

        print("\n" + "=" * 80)
        print("RECOMMENDATIONS")
        print("=" * 80)
        print("""
1. BACKGROUND NORMALIZATION (Recommended):
   - Add a preprocessing step to normalize backgrounds to pure white
   - This removes the shortcut the model might be learning

2. DATA AUGMENTATION:
   - Add artificial grain/texture to forged images during training
   - Remove grain from genuine images to balance the dataset
   
3. BETTER PREPROCESSING OPTIONS:
   a) Background Subtraction: Estimate and remove background pattern
   b) Adaptive Thresholding: Focus only on signature strokes
   c) Background Equalization: Match background statistics between classes

4. RE-TRAIN THE MODEL:
   - After applying background normalization
   - The model will learn to focus on signature characteristics
   - Not on background artifacts
""")
    else:
        print("\n✅ No significant background bias detected.")
        print("   The model should be learning signature characteristics, not backgrounds.")

    return significant_differences


def visualize_examples(genuine_stats: list, forged_stats: list, data_dir: str, output_path: str = "background_analysis.png"):
    """Create visualization of typical genuine vs forged backgrounds"""
    data_path = Path(data_dir)

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    fig.suptitle("Background Comparison: Genuine vs Forged Signatures", fontsize=14)

    # Find examples with different background types
    genuine_with_grain = [s for s in genuine_stats if s.get("has_grain", False)][:2]
    forged_clean = [s for s in forged_stats if s.get("is_pure_white", False)][:2]

    examples = [
        (genuine_with_grain, "Genuine (with grain)", 0),
        (forged_clean, "Forged (clean)", 1)
    ]

    for stats_list, title, col_offset in examples:
        for i, stats in enumerate(stats_list[:2]):
            if i >= 2:
                break
            person = stats.get("person", "unknown")
            filename = stats.get("file", "unknown")
            img_path = data_path / person / filename

            if img_path.exists():
                img = np.array(Image.open(img_path).convert('L'))

                # Original image
                axes[0, col_offset*2 + i].imshow(img, cmap='gray')
                axes[0, col_offset*2 + i].set_title(f"{title}\n{filename[:15]}", fontsize=9)
                axes[0, col_offset*2 + i].axis('off')

                # Histogram
                axes[1, col_offset*2 + i].hist(img.flatten(), bins=50, color='blue', alpha=0.7)
                axes[1, col_offset*2 + i].set_title(f"Histogram\nmean={stats.get('bg_mean', 0):.1f}", fontsize=9)
                axes[1, col_offset*2 + i].set_xlim(0, 255)

                # Background variance map
                kernel_size = 5
                local_mean = cv2.blur(img.astype(np.float32), (kernel_size, kernel_size))
                local_sq_mean = cv2.blur((img.astype(np.float32))**2, (kernel_size, kernel_size))
                local_var = local_sq_mean - local_mean**2
                axes[2, col_offset*2 + i].imshow(local_var, cmap='hot')
                axes[2, col_offset*2 + i].set_title(f"Local Variance\nstd={stats.get('bg_std', 0):.1f}", fontsize=9)
                axes[2, col_offset*2 + i].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"\nVisualization saved to: {output_path}")
    plt.close()


def create_background_normalizer():
    """
    Create a preprocessing function that normalizes backgrounds
    """
    print("\n" + "=" * 80)
    print("SOLUTION: BACKGROUND NORMALIZATION PREPROCESSING")
    print("=" * 80)

    code = '''
def normalize_background(img: np.ndarray, target_bg_value: int = 255) -> np.ndarray:
    """
    Normalize background to pure white, preserving signature strokes.
    
    This removes background artifacts that could bias the model:
    - Scanner grain/texture
    - Off-white/creamy backgrounds
    - Uneven illumination
    
    Args:
        img: Grayscale image (numpy array)
        target_bg_value: Target background intensity (255 = white)
    
    Returns:
        Image with normalized background
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    # Step 1: Estimate background using morphological opening
    # Large kernel to "fill in" signature strokes with background
    kernel_size = 51  # Adjust based on stroke width
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    background = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
    
    # Step 2: Smooth the background estimate
    background = cv2.GaussianBlur(background, (21, 21), 0)
    
    # Step 3: Calculate correction factor
    # We want: corrected_bg = target_bg_value
    # So: correction = target_bg_value / background
    background_float = background.astype(np.float32)
    background_float = np.maximum(background_float, 1)  # Avoid division by zero
    
    correction = target_bg_value / background_float
    
    # Step 4: Apply correction
    corrected = img.astype(np.float32) * correction
    corrected = np.clip(corrected, 0, 255).astype(np.uint8)
    
    # Step 5: Optional - enhance signature contrast after background normalization
    # Find signature pixels and enhance their darkness
    _, mask = cv2.threshold(corrected, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    signature_mask = mask < 127  # Dark pixels = signature
    
    # Slightly darken signature for better contrast
    result = corrected.copy()
    result[signature_mask] = np.clip(result[signature_mask] * 0.8, 0, 255).astype(np.uint8)
    
    return result


def normalize_background_simple(img: np.ndarray, percentile: int = 95) -> np.ndarray:
    """
    Simple background normalization using percentile-based scaling.
    
    Faster than morphological approach but slightly less accurate.
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    # Assume the brightest pixels are background
    bg_value = np.percentile(img, percentile)
    
    if bg_value < 200:  # Image might be inverted or very dark
        return img
    
    # Scale so that background becomes 255
    scale = 255.0 / bg_value
    normalized = np.clip(img.astype(np.float32) * scale, 0, 255).astype(np.uint8)
    
    return normalized
'''
    print(code)
    return code


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Analyze background bias in signature dataset")
    parser.add_argument("--data-dir", type=str, default="data/signatures/train",
                       help="Path to training data directory")
    parser.add_argument("--sample-size", type=int, default=5,
                       help="Number of samples per class per person (None for all)")
    parser.add_argument("--visualize", action="store_true",
                       help="Create visualization of examples")
    parser.add_argument("--output", type=str, default="logs/background_analysis.png",
                       help="Output path for visualization")

    args = parser.parse_args()

    print("=" * 80)
    print("BACKGROUND BIAS ANALYSIS FOR SIGNATURE DATASET")
    print("=" * 80)
    print(f"\nAnalyzing: {args.data_dir}")
    print(f"Sample size per class: {args.sample_size or 'all'}")

    # Run analysis
    genuine_stats, forged_stats = analyze_dataset(args.data_dir, args.sample_size)

    print(f"\nAnalyzed {len(genuine_stats)} genuine and {len(forged_stats)} forged images")

    # Print comparison
    significant_diffs = print_comparison(genuine_stats, forged_stats)

    # Create visualization if requested
    if args.visualize:
        visualize_examples(genuine_stats, forged_stats, args.data_dir, args.output)

    # Show solution code
    if significant_diffs:
        create_background_normalizer()

    # Save detailed stats to JSON
    stats_output = {
        "genuine": genuine_stats,
        "forged": forged_stats,
        "significant_differences": significant_diffs
    }

    output_json = Path(args.output).with_suffix('.json') if args.output else Path("logs/background_analysis.json")
    output_json.parent.mkdir(parents=True, exist_ok=True)

    with open(output_json, 'w') as f:
        json.dump(stats_output, f, indent=2, default=str)

    print(f"\nDetailed statistics saved to: {output_json}")

