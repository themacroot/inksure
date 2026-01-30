#!/usr/bin/env python3
"""
Preprocessing Diagnostic Tool for Signature Verification

Visualizes and logs preprocessing steps for both:
1. Siamese Models (CNN, FCN, ConvNeXt) - preserves grayscale intensity
2. DaGAM Classifier - graph-based processing

This helps diagnose why models may not be learning by showing
exactly what the model sees at each preprocessing step.

Usage:
    python utilities/diagnose_preprocessing.py
    python utilities/diagnose_preprocessing.py --image path/to/signature.png
    python utilities/diagnose_preprocessing.py --compare-all
"""
import sys
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image
from datetime import datetime
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))

from inksure.core.preprocessing import SignaturePreprocessor
from inksure.config import Settings


class PreprocessingDiagnostics:
    """
    Comprehensive preprocessing diagnostics for signature verification.
    Shows output at each step for both Siamese and DaGAM preprocessing.
    """

    def __init__(self, output_dir: str = "logs/preprocessing_diagnostics"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Create preprocessors for different model types
        self.preprocessors = {
            'siamese': SignaturePreprocessor(
                model_type='siamese',
                target_size=(155, 220),
                resize=True,
                binarize=False,  # Siamese preserves intensity
                contrast_enhance=False,
                denoise=True,
                remove_borders=True
            ),
            'siamese_fcn': SignaturePreprocessor(
                model_type='siamese',
                target_size=(155, 220),
                resize=False,  # FCN doesn't resize
                binarize=False,
                contrast_enhance=False,
                denoise=True,
                remove_borders=True
            ),
            'dagam_binarized': SignaturePreprocessor(
                model_type='graph',
                target_size=(224, 224),
                resize=True,
                binarize=True,  # DaGAM with binarization
                contrast_enhance=False,
                denoise=True,
                remove_borders=True
            ),
            'dagam_grayscale': SignaturePreprocessor(
                model_type='siamese',  # Use siamese preprocessing (no binarization)
                target_size=(224, 224),
                resize=True,
                binarize=False,  # DaGAM without binarization (recommended)
                contrast_enhance=False,
                denoise=True,
                remove_borders=True
            ),
        }

    def load_image(self, image_path: str) -> np.ndarray:
        """Load image as grayscale numpy array."""
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        return image

    def process_step_by_step(self, image: np.ndarray, preprocessor: SignaturePreprocessor) -> dict:
        """
        Process image step by step and record each intermediate result.

        Returns dict with each step's output and statistics.
        """
        steps = {}

        # Step 0: Original
        steps['0_original'] = {
            'image': image.copy(),
            'shape': image.shape,
            'min': image.min(),
            'max': image.max(),
            'mean': image.mean(),
            'std': image.std(),
            'unique_values': len(np.unique(image))
        }

        # Step 1: Grayscale (already grayscale, but apply any conversion)
        gray = preprocessor.to_grayscale(image) if hasattr(preprocessor, 'to_grayscale') else image.copy()
        steps['1_grayscale'] = {
            'image': gray.copy(),
            'shape': gray.shape,
            'min': gray.min(),
            'max': gray.max(),
            'mean': gray.mean(),
            'std': gray.std(),
            'unique_values': len(np.unique(gray))
        }

        # Step 2: Denoise
        if preprocessor.denoise:
            denoised = preprocessor.remove_noise(gray)
            step_name = '2_denoised'
        else:
            denoised = gray.copy()
            step_name = '2_denoise_SKIPPED'
        steps[step_name] = {
            'image': denoised.copy(),
            'shape': denoised.shape,
            'min': denoised.min(),
            'max': denoised.max(),
            'mean': denoised.mean(),
            'std': denoised.std(),
            'unique_values': len(np.unique(denoised))
        }

        # Step 3: Contrast Enhancement
        if preprocessor.contrast_enhance:
            enhanced = preprocessor.enhance_contrast(denoised)
            step_name = '3_contrast_enhanced'
        else:
            enhanced = denoised.copy()
            step_name = '3_contrast_SKIPPED'
        steps[step_name] = {
            'image': enhanced.copy(),
            'shape': enhanced.shape,
            'min': enhanced.min(),
            'max': enhanced.max(),
            'mean': enhanced.mean(),
            'std': enhanced.std(),
            'unique_values': len(np.unique(enhanced))
        }

        # Step 4: Binarization
        if preprocessor.binarize:
            binarized = preprocessor.binarize_image(enhanced)
            step_name = '4_binarized'
        else:
            binarized = enhanced.copy()
            step_name = '4_binarize_SKIPPED'
        steps[step_name] = {
            'image': binarized.copy(),
            'shape': binarized.shape,
            'min': binarized.min(),
            'max': binarized.max(),
            'mean': binarized.mean(),
            'std': binarized.std(),
            'unique_values': len(np.unique(binarized))
        }

        # Step 5: Crop to signature
        if preprocessor.remove_borders:
            cropped = preprocessor.crop_to_signature(binarized)
            step_name = '5_cropped'
        else:
            cropped = binarized.copy()
            step_name = '5_crop_SKIPPED'
        steps[step_name] = {
            'image': cropped.copy(),
            'shape': cropped.shape,
            'min': cropped.min(),
            'max': cropped.max(),
            'mean': cropped.mean(),
            'std': cropped.std(),
            'unique_values': len(np.unique(cropped))
        }

        # Step 6: Resize
        if preprocessor.resize:
            resized = preprocessor.resize_image(cropped)
            step_name = f'6_resized_{preprocessor.target_size}'
        else:
            resized = cropped.copy()
            step_name = '6_resize_SKIPPED'
        steps[step_name] = {
            'image': resized.copy(),
            'shape': resized.shape,
            'min': resized.min(),
            'max': resized.max(),
            'mean': resized.mean(),
            'std': resized.std(),
            'unique_values': len(np.unique(resized))
        }

        # Step 7: Normalize
        normalized = preprocessor.normalize_image(resized)
        steps['7_normalized'] = {
            'image': normalized.copy(),
            'shape': normalized.shape,
            'min': normalized.min(),
            'max': normalized.max(),
            'mean': normalized.mean(),
            'std': normalized.std(),
            'unique_values': len(np.unique(np.round(normalized * 255).astype(np.uint8)))
        }

        return steps

    def visualize_steps(self, steps: dict, title: str, save_path: Path):
        """Create visualization of all preprocessing steps."""
        n_steps = len(steps)
        n_cols = 4
        n_rows = (n_steps + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes

        for i, (step_name, data) in enumerate(steps.items()):
            if i < len(axes):
                img = data['image']

                # Convert normalized float to displayable uint8
                if img.dtype == np.float64 or img.dtype == np.float32:
                    display_img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
                else:
                    display_img = img

                axes[i].imshow(display_img, cmap='gray', vmin=0, vmax=255)

                # Create info text
                info = f"Shape: {data['shape']}\n"
                info += f"Range: [{data['min']:.2f}, {data['max']:.2f}]\n"
                info += f"Mean: {data['mean']:.2f}, Std: {data['std']:.2f}\n"
                info += f"Unique: {data['unique_values']}"

                axes[i].set_title(f"{step_name}\n{info}", fontsize=9)
                axes[i].axis('off')

        # Hide unused axes
        for i in range(len(steps), len(axes)):
            axes[i].axis('off')

        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        logger.info(f"Saved visualization to: {save_path}")

    def log_statistics(self, steps: dict, preprocessor_name: str):
        """Log detailed statistics for each step."""
        logger.info(f"\n{'='*60}")
        logger.info(f"PREPROCESSING STATISTICS: {preprocessor_name}")
        logger.info(f"{'='*60}")

        for step_name, data in steps.items():
            logger.info(f"\n{step_name}:")
            logger.info(f"  Shape: {data['shape']}")
            logger.info(f"  Value range: [{data['min']:.4f}, {data['max']:.4f}]")
            logger.info(f"  Mean: {data['mean']:.4f}")
            logger.info(f"  Std: {data['std']:.4f}")
            logger.info(f"  Unique values: {data['unique_values']}")

            # Warnings for potential issues
            if data['unique_values'] <= 2:
                logger.warning(f"  ⚠️ BINARY IMAGE - only {data['unique_values']} unique values!")
            if data['std'] < 0.01 and '7_normalized' in step_name:
                logger.warning(f"  ⚠️ VERY LOW VARIANCE - model may not learn!")

    def compare_preprocessors(self, image_path: str):
        """
        Compare all preprocessors on the same image.
        Shows how different preprocessing affects the model input.
        """
        image = self.load_image(image_path)
        image_name = Path(image_path).stem

        logger.info(f"\n{'#'*70}")
        logger.info(f"COMPARING PREPROCESSORS FOR: {image_path}")
        logger.info(f"{'#'*70}")

        results = {}

        for name, preprocessor in self.preprocessors.items():
            logger.info(f"\n--- Processing with {name} ---")
            steps = self.process_step_by_step(image, preprocessor)
            results[name] = steps

            # Log statistics
            self.log_statistics(steps, name)

            # Save visualization
            save_path = self.output_dir / f"{self.timestamp}_{image_name}_{name}.png"
            self.visualize_steps(steps, f"{name.upper()} Preprocessing\n{image_path}", save_path)

        # Create comparison visualization
        self.create_comparison_figure(results, image_path)

        return results

    def create_comparison_figure(self, results: dict, image_path: str):
        """Create a side-by-side comparison of all preprocessors."""
        image_name = Path(image_path).stem
        n_preprocessors = len(results)

        fig, axes = plt.subplots(n_preprocessors, 4, figsize=(16, 4 * n_preprocessors))

        for i, (name, steps) in enumerate(results.items()):
            # Get key steps
            step_keys = list(steps.keys())
            display_steps = [
                step_keys[0],  # Original
                [k for k in step_keys if 'binariz' in k.lower() or 'binarize_SKIPPED' in k][0] if any('binariz' in k.lower() for k in step_keys) else step_keys[3],
                [k for k in step_keys if 'resize' in k.lower() or 'resize_SKIPPED' in k][0] if any('resize' in k.lower() for k in step_keys) else step_keys[-2],
                step_keys[-1],  # Final normalized
            ]

            for j, step_key in enumerate(display_steps):
                if step_key in steps:
                    data = steps[step_key]
                    img = data['image']

                    if img.dtype in [np.float64, np.float32]:
                        display_img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
                    else:
                        display_img = img

                    axes[i, j].imshow(display_img, cmap='gray', vmin=0, vmax=255)
                    axes[i, j].set_title(f"{step_key}\n{data['shape']}", fontsize=9)
                    axes[i, j].axis('off')

            # Add preprocessor name on the left
            axes[i, 0].set_ylabel(name, fontsize=12, fontweight='bold', rotation=0, labelpad=60)

        plt.suptitle(f"Preprocessor Comparison: {image_name}", fontsize=14, fontweight='bold')
        plt.tight_layout()

        save_path = self.output_dir / f"{self.timestamp}_{image_name}_comparison.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        logger.info(f"\nSaved comparison figure to: {save_path}")

    def analyze_genuine_vs_forged(self, genuine_path: str, forged_path: str):
        """
        Analyze how preprocessing affects genuine vs forged signatures.
        Shows if preprocessing destroys discriminative features.
        """
        logger.info(f"\n{'#'*70}")
        logger.info(f"GENUINE vs FORGED ANALYSIS")
        logger.info(f"{'#'*70}")

        genuine = self.load_image(genuine_path)
        forged = self.load_image(forged_path)

        fig, axes = plt.subplots(len(self.preprocessors), 4, figsize=(16, 4 * len(self.preprocessors)))

        for i, (name, preprocessor) in enumerate(self.preprocessors.items()):
            # Process both images
            genuine_steps = self.process_step_by_step(genuine, preprocessor)
            forged_steps = self.process_step_by_step(forged, preprocessor)

            # Get final normalized images
            genuine_final = genuine_steps['7_normalized']['image']
            forged_final = forged_steps['7_normalized']['image']

            # Compute difference metrics
            if genuine_final.shape == forged_final.shape:
                diff = np.abs(genuine_final - forged_final)
                mean_diff = diff.mean()
                max_diff = diff.max()
            else:
                # Resize for comparison
                h, w = min(genuine_final.shape[0], forged_final.shape[0]), min(genuine_final.shape[1], forged_final.shape[1])
                g_resized = cv2.resize(genuine_final, (w, h))
                f_resized = cv2.resize(forged_final, (w, h))
                diff = np.abs(g_resized - f_resized)
                mean_diff = diff.mean()
                max_diff = diff.max()

            # Display
            def to_display(img):
                if img.dtype in [np.float64, np.float32]:
                    return (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
                return img

            axes[i, 0].imshow(to_display(genuine_final), cmap='gray')
            axes[i, 0].set_title(f"Genuine\n{genuine_final.shape}", fontsize=9)
            axes[i, 0].axis('off')

            axes[i, 1].imshow(to_display(forged_final), cmap='gray')
            axes[i, 1].set_title(f"Forged\n{forged_final.shape}", fontsize=9)
            axes[i, 1].axis('off')

            axes[i, 2].imshow(to_display(diff if genuine_final.shape == forged_final.shape else cv2.resize(diff, (w, h))), cmap='hot')
            axes[i, 2].set_title(f"Difference\nMean: {mean_diff:.4f}", fontsize=9)
            axes[i, 2].axis('off')

            # Statistics
            stats_text = f"Preprocessor: {name}\n\n"
            stats_text += f"Genuine:\n  mean={genuine_final.mean():.4f}\n  std={genuine_final.std():.4f}\n\n"
            stats_text += f"Forged:\n  mean={forged_final.mean():.4f}\n  std={forged_final.std():.4f}\n\n"
            stats_text += f"Difference:\n  mean={mean_diff:.4f}\n  max={max_diff:.4f}"

            axes[i, 3].text(0.1, 0.5, stats_text, transform=axes[i, 3].transAxes,
                           fontsize=10, verticalalignment='center', fontfamily='monospace')
            axes[i, 3].axis('off')

            axes[i, 0].set_ylabel(name, fontsize=11, fontweight='bold', rotation=0, labelpad=80)

            # Log warnings
            if mean_diff < 0.02:
                logger.warning(f"⚠️ {name}: VERY LOW difference ({mean_diff:.4f}) - may not distinguish genuine/forged!")
            else:
                logger.info(f"✓ {name}: Good difference ({mean_diff:.4f})")

        plt.suptitle(f"Genuine vs Forged: Effect of Preprocessing", fontsize=14, fontweight='bold')
        plt.tight_layout()

        save_path = self.output_dir / f"{self.timestamp}_genuine_vs_forged.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        logger.info(f"\nSaved genuine vs forged analysis to: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Diagnose preprocessing for signature verification")
    parser.add_argument('--image', '-i', type=str, help="Path to a single image to analyze")
    parser.add_argument('--compare-all', '-c', action='store_true', help="Compare all preprocessors on sample images")
    parser.add_argument('--genuine', '-g', type=str, help="Path to genuine signature")
    parser.add_argument('--forged', '-f', type=str, help="Path to forged signature")
    parser.add_argument('--output-dir', '-o', type=str, default="logs/preprocessing_diagnostics")
    args = parser.parse_args()

    logger.info("=" * 70)
    logger.info("PREPROCESSING DIAGNOSTICS FOR SIGNATURE VERIFICATION")
    logger.info("=" * 70)

    diagnostics = PreprocessingDiagnostics(output_dir=args.output_dir)

    if args.image:
        # Analyze single image
        diagnostics.compare_preprocessors(args.image)

    elif args.genuine and args.forged:
        # Analyze genuine vs forged
        diagnostics.analyze_genuine_vs_forged(args.genuine, args.forged)

    elif args.compare_all:
        # Find sample images from training data
        data_dir = Path("data/signatures/train")
        if not data_dir.exists():
            logger.error(f"Training data not found at {data_dir}")
            return

        person_dirs = sorted(data_dir.glob("person_*"))
        if not person_dirs:
            logger.error("No person directories found!")
            return

        # Use first person
        person = person_dirs[0]
        genuine_files = sorted(person.glob("genuine_*.png"))
        forged_files = sorted(person.glob("forged_*.png"))

        if genuine_files:
            # Analyze one genuine image
            diagnostics.compare_preprocessors(str(genuine_files[0]))

        if genuine_files and forged_files:
            # Compare genuine vs forged
            diagnostics.analyze_genuine_vs_forged(str(genuine_files[0]), str(forged_files[0]))

    else:
        # Default: find and analyze sample images
        logger.info("\nNo arguments provided. Looking for sample images...")

        data_dir = Path("data/signatures/train")
        if data_dir.exists():
            person_dirs = sorted(data_dir.glob("person_*"))
            if person_dirs:
                person = person_dirs[0]
                genuine = sorted(person.glob("genuine_*.png"))
                forged = sorted(person.glob("forged_*.png"))

                if genuine:
                    logger.info(f"\nAnalyzing: {genuine[0]}")
                    diagnostics.compare_preprocessors(str(genuine[0]))

                if genuine and forged:
                    logger.info(f"\nComparing genuine vs forged...")
                    diagnostics.analyze_genuine_vs_forged(str(genuine[0]), str(forged[0]))
            else:
                logger.error("No person directories found in training data")
        else:
            logger.error(f"Training data directory not found: {data_dir}")
            logger.info("\nUsage examples:")
            logger.info("  python utilities/diagnose_preprocessing.py --image path/to/image.png")
            logger.info("  python utilities/diagnose_preprocessing.py --genuine gen.png --forged forg.png")
            logger.info("  python utilities/diagnose_preprocessing.py --compare-all")

    logger.info(f"\n{'='*70}")
    logger.info(f"Results saved to: {args.output_dir}")
    logger.info(f"{'='*70}")


if __name__ == "__main__":
    main()

