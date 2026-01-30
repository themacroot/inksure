#!/usr/bin/env python3
"""
Visualization Script for Signature Preprocessing and CNN Feature Extraction
Shows output at each step of preprocessing and convolution layers

Supports both model types:
- Fixed: Original SigNet (resizes to 155x220)
- FCN: Fully Convolutional (preserves original size)
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
import cv2
from PIL import Image
import argparse

sys.path.insert(0, str(Path(__file__).parent))

from inksure.config import Settings
from inksure.core import load_model, load_model_fcn, SignaturePreprocessor


def visualize_preprocessing_steps(image_path: str, preprocessor: SignaturePreprocessor, output_dir: str = "logs/visualization"):
    """
    Visualize each step of the preprocessing pipeline
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load original image
    original = np.array(Image.open(image_path))
    print(f"Original image shape: {original.shape}")

    steps = []
    titles = []

    # Step 0: Original
    steps.append(original if len(original.shape) == 2 else cv2.cvtColor(original, cv2.COLOR_RGB2GRAY))
    titles.append(f"0. Original\n{original.shape}")

    # Step 1: Grayscale
    if len(original.shape) == 3:
        gray = preprocessor.to_grayscale(original)
    else:
        gray = original.copy()
    steps.append(gray)
    titles.append(f"1. Grayscale\n{gray.shape}")

    # Step 2: Denoise (only if enabled)
    if preprocessor.denoise:
        denoised = preprocessor.remove_noise(gray)
        steps.append(denoised)
        titles.append(f"2. Denoised\n{denoised.shape}")
    else:
        denoised = gray
        steps.append(denoised)
        titles.append(f"2. Denoise SKIP\n{denoised.shape}")

    # Step 3: Contrast Enhancement (only if enabled)
    if preprocessor.contrast_enhance:
        enhanced = preprocessor.enhance_contrast(denoised)
        steps.append(enhanced)
        titles.append(f"3. CLAHE Enhanced\n{enhanced.shape}")
    else:
        enhanced = denoised
        steps.append(enhanced)
        titles.append(f"3. CLAHE SKIP\n{enhanced.shape}")

    # Step 4: Binarization (only if enabled)
    if preprocessor.binarize:
        binary = preprocessor.binarize_image(enhanced)
        steps.append(binary)
        titles.append(f"4. Binarized\n{binary.shape}")
    else:
        binary = enhanced
        steps.append(binary)
        titles.append(f"4. Binarize SKIP\n{binary.shape}")

    # Step 5: Crop to signature (only if enabled)
    if preprocessor.remove_borders:
        cropped = preprocessor.crop_to_signature(binary)
        steps.append(cropped)
        titles.append(f"5. Cropped\n{cropped.shape}")
    else:
        cropped = binary
        steps.append(cropped)
        titles.append(f"5. Crop SKIP\n{cropped.shape}")

    # Step 6: Resize to target (only if resize=True)
    if preprocessor.resize:
        resized = preprocessor.resize_image(cropped)
        steps.append(resized)
        titles.append(f"6. Resized to {preprocessor.target_size}\n{resized.shape}")
    else:
        resized = cropped  # No resize for FCN!
        steps.append(resized)
        titles.append(f"6. NO RESIZE\n{resized.shape}")

    # Step 7: Normalized
    normalized = preprocessor.normalize_image(resized)
    steps.append((normalized * 255).astype(np.uint8))  # Convert back for visualization
    titles.append(f"7. Normalized\n{normalized.shape}")

    # Plot all steps
    n_steps = len(steps)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for i, (img, title) in enumerate(zip(steps, titles)):
        if i < len(axes):
            axes[i].imshow(img, cmap='gray')
            axes[i].set_title(title, fontsize=10)
            axes[i].axis('off')

    # Hide unused axes
    for i in range(n_steps, len(axes)):
        axes[i].axis('off')

    plt.suptitle(f"Preprocessing: {Path(image_path).name} (binarize={preprocessor.binarize})", fontsize=14, fontweight='bold')
    plt.tight_layout()

    save_path = output_path / f"preprocessing_{Path(image_path).stem}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved preprocessing visualization to: {save_path}")

    return normalized


def visualize_cnn_layers(model, tensor: torch.Tensor, output_dir: str = "logs/visualization", prefix: str = ""):
    """
    Visualize activations at each CNN layer for FIXED model
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    device = next(model.parameters()).device
    tensor = tensor.to(device)

    encoder = model.encoder
    encoder.eval()

    activations = {}

    with torch.no_grad():
        x = tensor

        # Input
        activations['0_input'] = x.cpu().numpy()

        # Conv1 block
        x = encoder.conv1(x)
        activations['1_conv1'] = x.cpu().numpy()
        x = encoder.bn1(x)
        x = torch.relu(x)
        activations['2_conv1_bn_relu'] = x.cpu().numpy()
        x = encoder.pool1(x)
        activations['3_conv1_pool'] = x.cpu().numpy()

        # Conv2 block
        x = encoder.pad2(x)
        x = encoder.conv2(x)
        activations['4_conv2'] = x.cpu().numpy()
        x = encoder.bn2(x)
        x = torch.relu(x)
        activations['5_conv2_bn_relu'] = x.cpu().numpy()
        x = encoder.pool2(x)
        x = encoder.dropout2(x)
        activations['6_conv2_pool'] = x.cpu().numpy()

        # Conv3 block
        x = encoder.pad3(x)
        x = encoder.conv3(x)
        x = torch.relu(x)
        activations['7_conv3_relu'] = x.cpu().numpy()

        # Conv4 block
        x = encoder.pad4(x)
        x = encoder.conv4(x)
        x = torch.relu(x)
        activations['8_conv4_relu'] = x.cpu().numpy()
        x = encoder.pool4(x)
        x = encoder.dropout4(x)
        activations['9_conv4_pool'] = x.cpu().numpy()

        # Flatten and FC
        x = x.view(-1, encoder._flatten_size)
        x = torch.relu(encoder.fc1(x))
        x = encoder.dropout_fc1(x)
        activations['10_fc1'] = x.cpu().numpy()

        x = torch.relu(encoder.fc2(x))
        x = torch.nn.functional.normalize(x, p=2, dim=1)
        activations['11_embedding'] = x.cpu().numpy()

    # Visualize convolution layers
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()

    layer_info = [
        ('0_input', 'Input (1ch)', 0),
        ('1_conv1', 'Conv1: 96 filters, 11x11, stride 4', 4),
        ('3_conv1_pool', 'Conv1 + Pool', 4),
        ('4_conv2', 'Conv2: 256 filters, 5x5', 8),
        ('6_conv2_pool', 'Conv2 + Pool', 8),
        ('7_conv3_relu', 'Conv3: 384 filters, 3x3', 16),
        ('8_conv4_relu', 'Conv4: 256 filters, 3x3', 8),
        ('9_conv4_pool', 'Conv4 + Pool (final conv)', 8),
    ]

    for i, (key, title, n_show) in enumerate(layer_info):
        if key in activations and i < len(axes):
            act = activations[key][0]  # First batch item

            if len(act.shape) == 3:  # Conv layer (C, H, W)
                n_channels = act.shape[0]
                # Show grid of first n_show channels
                n_show = min(n_show if n_show > 0 else n_channels, n_channels, 16)

                # Create grid
                grid_size = int(np.ceil(np.sqrt(n_show)))
                grid = np.zeros((grid_size * act.shape[1], grid_size * act.shape[2]))

                for j in range(n_show):
                    row = j // grid_size
                    col = j % grid_size
                    grid[row*act.shape[1]:(row+1)*act.shape[1],
                         col*act.shape[2]:(col+1)*act.shape[2]] = act[j]

                axes[i].imshow(grid, cmap='viridis')
                axes[i].set_title(f"{title}\nShape: {act.shape}", fontsize=9)
            else:
                axes[i].bar(range(len(act)), act)
                axes[i].set_title(f"{title}\nShape: {act.shape}", fontsize=9)

            axes[i].axis('off' if len(act.shape) == 3 else 'on')

    # Show embedding
    if '11_embedding' in activations:
        emb = activations['11_embedding'][0]
        axes[-2].bar(range(len(emb)), emb, width=1.0)
        axes[-2].set_title(f"Final Embedding (128-dim)\nL2 norm: {np.linalg.norm(emb):.4f}", fontsize=9)
        axes[-2].set_xlabel("Dimension")
        axes[-2].set_ylabel("Value")

    # Hide last axis
    axes[-1].axis('off')

    for ax in axes[8:-2]:
        ax.axis('off')

    plt.suptitle(f"CNN Feature Extraction Layers (Fixed Model) {prefix}", fontsize=14, fontweight='bold')
    plt.tight_layout()

    save_path = output_path / f"cnn_layers_{prefix}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved CNN visualization to: {save_path}")

    return activations


def visualize_cnn_layers_fcn(model, tensor: torch.Tensor, output_dir: str = "logs/visualization", prefix: str = ""):
    """
    Visualize activations at each CNN layer for FCN model
    FCN uses Global Average Pooling and Conv1x1 instead of FC layers
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    device = next(model.parameters()).device
    tensor = tensor.to(device)

    encoder = model.encoder
    encoder.eval()

    activations = {}

    print(f"  Input tensor shape: {tensor.shape}")

    with torch.no_grad():
        x = tensor

        # Input
        activations['0_input'] = x.cpu().numpy()

        # Conv1 block
        x = encoder.conv1(x)
        activations['1_conv1'] = x.cpu().numpy()
        x = encoder.bn1(x)
        x = torch.relu(x)
        activations['2_conv1_bn_relu'] = x.cpu().numpy()
        x = encoder.pool1(x)
        activations['3_conv1_pool'] = x.cpu().numpy()

        # Conv2 block
        x = encoder.conv2(x)
        activations['4_conv2'] = x.cpu().numpy()
        x = encoder.bn2(x)
        x = torch.relu(x)
        activations['5_conv2_bn_relu'] = x.cpu().numpy()
        x = encoder.pool2(x)
        x = encoder.dropout2(x)
        activations['6_conv2_pool'] = x.cpu().numpy()

        # Conv3 block
        x = encoder.conv3(x)
        x = encoder.bn3(x)
        x = torch.relu(x)
        activations['7_conv3_relu'] = x.cpu().numpy()

        # Conv4 block
        x = encoder.conv4(x)
        x = encoder.bn4(x)
        x = torch.relu(x)
        activations['8_conv4_relu'] = x.cpu().numpy()
        x = encoder.pool4(x)
        x = encoder.dropout4(x)
        activations['9_conv4_pool'] = x.cpu().numpy()

        # Global Average Pooling - key difference from fixed model!
        x = encoder.global_avg_pool(x)
        activations['10_global_avg_pool'] = x.cpu().numpy()

        # FC layers as Conv1x1
        x = torch.relu(encoder.fc_conv1(x))
        x = encoder.dropout_fc1(x)
        activations['11_fc_conv1'] = x.cpu().numpy()

        x = torch.relu(encoder.fc_conv2(x))
        x = x.view(x.size(0), -1)
        x = torch.nn.functional.normalize(x, p=2, dim=1)
        activations['12_embedding'] = x.cpu().numpy()

    # Visualize convolution layers
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()

    layer_info = [
        ('0_input', 'Input (1ch) - Original Size!', 0),
        ('1_conv1', 'Conv1: 96 filters, 11x11, stride 4', 4),
        ('3_conv1_pool', 'Conv1 + Pool', 4),
        ('4_conv2', 'Conv2: 256 filters, 5x5', 8),
        ('6_conv2_pool', 'Conv2 + Pool', 8),
        ('7_conv3_relu', 'Conv3: 384 filters, 3x3', 16),
        ('8_conv4_relu', 'Conv4: 256 filters, 3x3', 8),
        ('9_conv4_pool', 'Conv4 + Pool', 8),
        ('10_global_avg_pool', 'Global Avg Pool (256→1x1)', 0),
    ]

    for i, (key, title, n_show) in enumerate(layer_info):
        if key in activations and i < len(axes):
            act = activations[key][0]  # First batch item

            if len(act.shape) == 3:  # Conv layer (C, H, W)
                n_channels = act.shape[0]
                if act.shape[1] == 1 and act.shape[2] == 1:
                    # Global avg pool output - show as bar chart
                    axes[i].bar(range(min(64, n_channels)), act[:64, 0, 0])
                    axes[i].set_title(f"{title}\nShape: {act.shape} (showing 64/{n_channels})", fontsize=9)
                else:
                    # Show grid of first n_show channels
                    n_show = min(n_show if n_show > 0 else n_channels, n_channels, 16)
                    grid_size = int(np.ceil(np.sqrt(n_show)))
                    grid = np.zeros((grid_size * act.shape[1], grid_size * act.shape[2]))

                    for j in range(n_show):
                        row = j // grid_size
                        col = j % grid_size
                        grid[row*act.shape[1]:(row+1)*act.shape[1],
                             col*act.shape[2]:(col+1)*act.shape[2]] = act[j]

                    axes[i].imshow(grid, cmap='viridis')
                    axes[i].set_title(f"{title}\nShape: {act.shape}", fontsize=9)
                    axes[i].axis('off')
            else:
                axes[i].bar(range(len(act)), act)
                axes[i].set_title(f"{title}\nShape: {act.shape}", fontsize=9)

    # Show embedding
    if '12_embedding' in activations:
        emb = activations['12_embedding'][0]
        axes[-2].bar(range(len(emb)), emb, width=1.0)
        axes[-2].set_title(f"Final Embedding (128-dim)\nL2 norm: {np.linalg.norm(emb):.4f}", fontsize=9)
        axes[-2].set_xlabel("Dimension")
        axes[-2].set_ylabel("Value")

    # Hide unused axes
    axes[-1].axis('off')
    for ax in axes[9:-2]:
        ax.axis('off')

    plt.suptitle(f"FCN Feature Extraction (No Resize!) {prefix}", fontsize=14, fontweight='bold')
    plt.tight_layout()

    save_path = output_path / f"cnn_layers_fcn_{prefix}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved FCN CNN visualization to: {save_path}")

    return activations


def visualize_signature_pair(
    img1_path: str,
    img2_path: str,
    label: str,
    settings: Settings,
    model,
    model_type: str = "fixed",
    output_dir: str = "logs/visualization"
):
    """
    Visualize preprocessing and CNN features for a signature pair

    Args:
        img1_path: Path to first image
        img2_path: Path to second image
        label: Label for the pair
        settings: Settings object
        model: Loaded model (SiameseNetwork or SiameseNetworkFCN)
        model_type: "fixed" or "fcn"
        output_dir: Output directory
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Create preprocessor based on model type
    resize = model_type != "fcn"
    preprocessor = SignaturePreprocessor(
        target_size=settings.preprocessing.target_size,
        resize=resize,  # FCN doesn't resize!
        grayscale=settings.preprocessing.grayscale,
        normalize=settings.preprocessing.normalize,
        denoise=settings.preprocessing.denoise,
        binarize=settings.preprocessing.binarize,
        contrast_enhance=settings.preprocessing.contrast_enhance,
        remove_borders=settings.preprocessing.remove_borders
    )

    print(f"\n{'='*60}")
    print(f"Processing Signature Pair: {label} (Model: {model_type.upper()})")
    print(f"Resize enabled: {resize}")
    print(f"Binarize: {preprocessor.binarize}")
    print(f"Contrast enhance: {preprocessor.contrast_enhance}")
    print(f"{'='*60}")

    # Visualize preprocessing for both images
    print(f"\n--- Image 1: {Path(img1_path).name} ---")
    processed1 = visualize_preprocessing_steps(img1_path, preprocessor, output_dir)

    print(f"\n--- Image 2: {Path(img2_path).name} ---")
    processed2 = visualize_preprocessing_steps(img2_path, preprocessor, output_dir)

    # Convert to tensors
    tensor1 = torch.from_numpy(processed1).unsqueeze(0).unsqueeze(0).float()
    tensor2 = torch.from_numpy(processed2).unsqueeze(0).unsqueeze(0).float()

    print(f"\nTensor 1 shape: {tensor1.shape}")
    print(f"Tensor 2 shape: {tensor2.shape}")

    # Visualize CNN layers based on model type
    if model_type == "fcn":
        print(f"\n--- FCN CNN Features for Image 1 ---")
        act1 = visualize_cnn_layers_fcn(model, tensor1, output_dir, f"{label}_img1")

        print(f"\n--- FCN CNN Features for Image 2 ---")
        act2 = visualize_cnn_layers_fcn(model, tensor2, output_dir, f"{label}_img2")

        emb_key = '12_embedding'
    else:
        print(f"\n--- CNN Features for Image 1 ---")
        act1 = visualize_cnn_layers(model, tensor1, output_dir, f"{label}_img1")

        print(f"\n--- CNN Features for Image 2 ---")
        act2 = visualize_cnn_layers(model, tensor2, output_dir, f"{label}_img2")

        emb_key = '11_embedding'

    # Compare embeddings
    emb1 = act1[emb_key][0]
    emb2 = act2[emb_key][0]

    # Calculate similarity
    cosine_sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
    euclidean_dist = np.linalg.norm(emb1 - emb2)

    # Plot comparison
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    # Original images
    axes[0, 0].imshow(np.array(Image.open(img1_path).convert('L')), cmap='gray')
    axes[0, 0].set_title(f"Image 1: {Path(img1_path).name}", fontsize=10)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(np.array(Image.open(img2_path).convert('L')), cmap='gray')
    axes[0, 1].set_title(f"Image 2: {Path(img2_path).name}", fontsize=10)
    axes[0, 1].axis('off')

    # Preprocessed
    axes[1, 0].imshow(processed1, cmap='gray')
    axes[1, 0].set_title(f"Preprocessed 1: {processed1.shape}\n{'(Original size)' if not resize else '(Resized)'}", fontsize=10)
    axes[1, 0].axis('off')

    axes[1, 1].imshow(processed2, cmap='gray')
    axes[1, 1].set_title(f"Preprocessed 2: {processed2.shape}\n{'(Original size)' if not resize else '(Resized)'}", fontsize=10)
    axes[1, 1].axis('off')

    # Embeddings comparison
    x = np.arange(128)
    width = 0.35
    axes[0, 2].bar(x - width/2, emb1, width, label='Image 1', alpha=0.7)
    axes[0, 2].bar(x + width/2, emb2, width, label='Image 2', alpha=0.7)
    axes[0, 2].set_title('Embedding Comparison', fontsize=10)
    axes[0, 2].set_xlabel('Dimension')
    axes[0, 2].set_ylabel('Value')
    axes[0, 2].legend()

    # Similarity metrics
    metrics_text = f"""
    Model Type: {model_type.upper()}
    Resize: {'Yes' if resize else 'No (Original Size)'}
    Pair Type: {label}
    
    Cosine Similarity: {cosine_sim:.4f}
    Euclidean Distance: {euclidean_dist:.4f}
    
    Embedding 1 Norm: {np.linalg.norm(emb1):.4f}
    Embedding 2 Norm: {np.linalg.norm(emb2):.4f}
    
    Decision Threshold: 0.85
    Result: {"MATCH (Genuine)" if cosine_sim >= 0.85 else "NO MATCH (Potential Forgery)" if cosine_sim < 0.60 else "BORDERLINE (Manual Review)"}
    """

    axes[1, 2].text(0.1, 0.5, metrics_text, transform=axes[1, 2].transAxes,
                    fontsize=11, verticalalignment='center', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    axes[1, 2].axis('off')
    axes[1, 2].set_title('Similarity Metrics', fontsize=10)

    plt.suptitle(f"Signature Pair Analysis ({model_type.upper()} Model): {label}", fontsize=14, fontweight='bold')
    plt.tight_layout()

    save_path = output_path / f"pair_comparison_{model_type}_{label}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved pair comparison to: {save_path}")

    return cosine_sim, euclidean_dist


def main():
    """Main visualization function"""
    # Parse arguments
    parser = argparse.ArgumentParser(description="Visualize signature preprocessing and CNN features")
    parser.add_argument(
        "--model-type", "-m",
        type=str,
        choices=["fixed", "fcn", "both"],
        default="both",
        help="Model type to visualize: 'fixed', 'fcn', or 'both' (default: both)"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="logs/visualization",
        help="Output directory for visualizations"
    )
    args = parser.parse_args()

    print("=" * 70)
    print("InkSure - Preprocessing & CNN Visualization Tool")
    print("=" * 70)

    # Load settings
    settings = Settings.from_yaml("config/config.yaml")
    print(f"\nTarget size: {settings.preprocessing.target_size}")
    print(f"Fixed model weights: {settings.model.weights_path}")
    print(f"FCN model weights: {settings.model.fcn_weights_path}")
    print(f"Model type to visualize: {args.model_type}")

    # Find sample signatures
    data_dir = Path("data/signatures/train")
    if not data_dir.exists():
        print(f"\nError: Training data not found at {data_dir}")
        print("Please ensure you have signature data in data/signatures/train/")
        return

    # Get first person with both genuine and forged
    person_dirs = sorted(data_dir.glob("person_*"))

    if not person_dirs:
        print("No person directories found!")
        return

    sample_person = person_dirs[0]
    genuine_files = sorted(sample_person.glob("genuine_*.png"))
    forged_files = sorted(sample_person.glob("forged_*.png"))

    if len(genuine_files) < 2:
        print(f"Not enough genuine signatures in {sample_person}")
        return

    print(f"\nUsing samples from: {sample_person.name}")
    print(f"  Genuine signatures: {len(genuine_files)}")
    print(f"  Forged signatures: {len(forged_files)}")

    # Process with selected model type(s)
    model_types = ["fixed", "fcn"] if args.model_type == "both" else [args.model_type]

    for model_type in model_types:
        print("\n" + "=" * 70)
        print(f"VISUALIZING WITH {model_type.upper()} MODEL")
        print("=" * 70)

        # Load appropriate model
        if model_type == "fcn":
            print(f"\nLoading FCN model from: {settings.model.fcn_weights_path}")
            model = load_model_fcn(
                weights_path=settings.model.fcn_weights_path,
                embedding_dim=settings.model.embedding_dim
            )
            print("FCN Model loaded! (No resizing - preserves original size)")
        else:
            print(f"\nLoading Fixed model from: {settings.model.weights_path}")
            model = load_model(
                weights_path=settings.model.weights_path,
                embedding_dim=settings.model.embedding_dim,
                input_size=settings.model.input_size
            )
            print(f"Fixed Model loaded! (Resizes to {settings.model.input_size})")

        # Test 1: Genuine-Genuine pair (should match)
        if len(genuine_files) >= 2:
            print("\n" + "="*60)
            print(f"TEST 1 ({model_type.upper()}): Genuine-Genuine Pair (Should Match)")
            print("="*60)
            sim1, dist1 = visualize_signature_pair(
                str(genuine_files[0]),
                str(genuine_files[1]),
                "genuine_genuine",
                settings,
                model,
                model_type=model_type,
                output_dir=args.output_dir
            )
            print(f"\nResult: Cosine Similarity = {sim1:.4f}, Distance = {dist1:.4f}")

        # Test 2: Genuine-Forged pair (should not match)
        if genuine_files and forged_files:
            print("\n" + "="*60)
            print(f"TEST 2 ({model_type.upper()}): Genuine-Forged Pair (Should NOT Match)")
            print("="*60)
            sim2, dist2 = visualize_signature_pair(
                str(genuine_files[0]),
                str(forged_files[0]),
                "genuine_forged",
                settings,
                model,
                model_type=model_type,
                output_dir=args.output_dir
            )
            print(f"\nResult: Cosine Similarity = {sim2:.4f}, Distance = {dist2:.4f}")

    print("\n" + "="*70)
    print("Visualization complete!")
    print(f"Check the '{args.output_dir}/' directory for output images.")
    print("="*70)

    # Summary
    print("\n--- MODEL COMPARISON ---")
    print("Fixed Model:")
    print("  - Resizes images to 155x220")
    print("  - Uses FC layers (flatten → 1024 → 128)")
    print("  - May lose fine details from resizing")
    print("\nFCN Model:")
    print("  - Preserves ORIGINAL image size (no resize!)")
    print("  - Uses Global Average Pooling + Conv1x1")
    print("  - Better for detailed signatures")
    print("\nFiles generated:")
    print(f"  - {args.output_dir}/preprocessing_*.png - Preprocessing steps")
    print(f"  - {args.output_dir}/cnn_layers_*.png - Fixed model CNN layers")
    print(f"  - {args.output_dir}/cnn_layers_fcn_*.png - FCN model CNN layers")
    print(f"  - {args.output_dir}/pair_comparison_*.png - Side-by-side comparisons")


if __name__ == "__main__":
    main()

