#!/usr/bin/env python3
"""
Comprehensive diagnosis of the high similarity issue
"""
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
import cv2

def main():
    print("=" * 70)
    print("COMPREHENSIVE SIMILARITY DIAGNOSIS")
    print("=" * 70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # =========================================================================
    # TEST 1: Check if preprocessing is destroying information
    # =========================================================================
    print("\n" + "=" * 70)
    print("TEST 1: PREPROCESSING ANALYSIS")
    print("=" * 70)

    from inksure.training.dataset import SignaturePreprocessorLight

    # Load actual signatures
    data_dir = Path("data/signatures/train/person_001")
    genuine_files = sorted(data_dir.glob("genuine_*.png"))
    forged_files = sorted(data_dir.glob("forged_*.png"))

    if genuine_files and forged_files:
        genuine_img = np.array(Image.open(genuine_files[0]).convert('L'))
        forged_img = np.array(Image.open(forged_files[0]).convert('L'))

        print(f"\nOriginal images:")
        print(f"  Genuine: {genuine_img.shape}, mean={genuine_img.mean():.2f}, std={genuine_img.std():.2f}")
        print(f"  Forged:  {forged_img.shape}, mean={forged_img.mean():.2f}, std={forged_img.std():.2f}")

        # Process with preprocessing
        preprocessor = SignaturePreprocessorLight(target_size=(155, 220))

        genuine_proc = preprocessor.process(genuine_img.copy())
        forged_proc = preprocessor.process(forged_img.copy())

        print(f"\nAfter preprocessing:")
        print(f"  Genuine: {genuine_proc.shape}, mean={genuine_proc.mean():.4f}, std={genuine_proc.std():.4f}")
        print(f"  Forged:  {forged_proc.shape}, mean={forged_proc.mean():.4f}, std={forged_proc.std():.4f}")

        # Check pixel-level similarity AFTER preprocessing
        pixel_diff = np.abs(genuine_proc - forged_proc).mean()
        pixel_corr = np.corrcoef(genuine_proc.flatten(), forged_proc.flatten())[0, 1]

        print(f"\n  Pixel-level difference (mean): {pixel_diff:.4f}")
        print(f"  Pixel-level correlation: {pixel_corr:.4f}")

        if pixel_corr > 0.9:
            print("\n  ⚠️  WARNING: Preprocessing makes images TOO SIMILAR!")
            print("  The binarization + cropping is destroying discriminative features!")

    # =========================================================================
    # TEST 2: Test with MINIMAL preprocessing (just resize)
    # =========================================================================
    print("\n" + "=" * 70)
    print("TEST 2: MINIMAL PREPROCESSING (just grayscale + resize)")
    print("=" * 70)

    from inksure.core import load_model

    model = load_model(
        weights_path='../weights/signet_paper_trained.pth',
        embedding_dim=128,
        input_size=(155, 220),
        device=device
    )
    model.eval()

    if genuine_files and forged_files:
        # Minimal preprocessing - just resize, no binarization
        def minimal_preprocess(img_array, target_size=(155, 220)):
            # Just resize with aspect ratio preservation
            h, w = img_array.shape[:2]
            target_h, target_w = target_size
            scale = min(target_w / w, target_h / h)
            new_w = int(w * scale)
            new_h = int(h * scale)

            resized = cv2.resize(img_array, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

            # Center on white canvas
            canvas = np.ones((target_h, target_w), dtype=np.uint8) * 255
            y_offset = (target_h - new_h) // 2
            x_offset = (target_w - new_w) // 2
            canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

            return canvas.astype(np.float32) / 255.0

        genuine_min = minimal_preprocess(genuine_img)
        forged_min = minimal_preprocess(forged_img)

        print(f"\nMinimal preprocessing (no binarization):")
        print(f"  Genuine: mean={genuine_min.mean():.4f}, std={genuine_min.std():.4f}")
        print(f"  Forged:  mean={forged_min.mean():.4f}, std={forged_min.std():.4f}")

        # Get embeddings
        with torch.no_grad():
            genuine_tensor = torch.from_numpy(genuine_min).unsqueeze(0).unsqueeze(0).float().to(device)
            forged_tensor = torch.from_numpy(forged_min).unsqueeze(0).unsqueeze(0).float().to(device)

            emb_genuine = model.get_embedding(genuine_tensor)
            emb_forged = model.get_embedding(forged_tensor)

            sim_minimal = F.cosine_similarity(emb_genuine, emb_forged).item()

        print(f"\n  Cosine similarity (minimal preproc): {sim_minimal:.4f}")

        # Now with FULL preprocessing
        genuine_full = preprocessor.process(genuine_img.copy())
        forged_full = preprocessor.process(forged_img.copy())

        with torch.no_grad():
            genuine_tensor = torch.from_numpy(genuine_full).unsqueeze(0).unsqueeze(0).float().to(device)
            forged_tensor = torch.from_numpy(forged_full).unsqueeze(0).unsqueeze(0).float().to(device)

            emb_genuine = model.get_embedding(genuine_tensor)
            emb_forged = model.get_embedding(forged_tensor)

            sim_full = F.cosine_similarity(emb_genuine, emb_forged).item()

        print(f"  Cosine similarity (full preproc):    {sim_full:.4f}")

        if sim_full > sim_minimal + 0.1:
            print("\n  ⚠️  PREPROCESSING IS THE PROBLEM!")
            print("  Binarization is destroying discriminative features.")

    # =========================================================================
    # TEST 3: Check embedding variance
    # =========================================================================
    print("\n" + "=" * 70)
    print("TEST 3: EMBEDDING VARIANCE ANALYSIS")
    print("=" * 70)

    all_genuine_embs = []
    all_forged_embs = []

    with torch.no_grad():
        for gf in genuine_files[:5]:
            img = np.array(Image.open(gf).convert('L'))
            proc = preprocessor.process(img)
            tensor = torch.from_numpy(proc).unsqueeze(0).unsqueeze(0).float().to(device)
            emb = model.get_embedding(tensor)
            all_genuine_embs.append(emb.cpu().numpy())

        for ff in forged_files[:5]:
            img = np.array(Image.open(ff).convert('L'))
            proc = preprocessor.process(img)
            tensor = torch.from_numpy(proc).unsqueeze(0).unsqueeze(0).float().to(device)
            emb = model.get_embedding(tensor)
            all_forged_embs.append(emb.cpu().numpy())

    genuine_embs = np.vstack(all_genuine_embs)
    forged_embs = np.vstack(all_forged_embs)

    print(f"\nGenuine embeddings (5 samples):")
    print(f"  Mean: {genuine_embs.mean():.4f}, Std: {genuine_embs.std():.4f}")
    print(f"  Per-dim std (avg): {genuine_embs.std(axis=0).mean():.4f}")

    print(f"\nForged embeddings (5 samples):")
    print(f"  Mean: {forged_embs.mean():.4f}, Std: {forged_embs.std():.4f}")
    print(f"  Per-dim std (avg): {forged_embs.std(axis=0).mean():.4f}")

    # Cross-class similarity
    cross_sims = []
    for g in genuine_embs:
        for f in forged_embs:
            sim = np.dot(g, f) / (np.linalg.norm(g) * np.linalg.norm(f))
            cross_sims.append(sim)

    # Same-class similarity
    same_sims = []
    for i in range(len(genuine_embs)):
        for j in range(i+1, len(genuine_embs)):
            sim = np.dot(genuine_embs[i], genuine_embs[j]) / (np.linalg.norm(genuine_embs[i]) * np.linalg.norm(genuine_embs[j]))
            same_sims.append(sim)

    print(f"\nGenuine-Genuine similarity: mean={np.mean(same_sims):.4f}, std={np.std(same_sims):.4f}")
    print(f"Genuine-Forged similarity:  mean={np.mean(cross_sims):.4f}, std={np.std(cross_sims):.4f}")

    if np.mean(cross_sims) > 0.9:
        print("\n  ⚠️  MODEL CANNOT DISCRIMINATE!")
        print("  Genuine and Forged embeddings are nearly identical.")

    # =========================================================================
    # DIAGNOSIS SUMMARY
    # =========================================================================
    print("\n" + "=" * 70)
    print("DIAGNOSIS SUMMARY")
    print("=" * 70)

    print("""
    LIKELY ROOT CAUSES:
    
    1. PREPROCESSING TOO AGGRESSIVE
       - Binarization (OTSU) removes stroke intensity information
       - CLAHE + binarization makes all signatures look similar
       - Border cropping removes spatial context
       
    2. MODEL TRAINED ON SIMILARLY-PROCESSED DATA
       - If training used same aggressive preprocessing,
         model learned that all signatures ARE similar
         
    3. PAIR EXPLOSION IN TRAINING (ChatGPT's point)
       - Same images seen thousands of times
       - Model memorizes images, not features
       
    RECOMMENDED FIXES (in order):
    
    1. IMMEDIATE: Disable binarization in preprocessing
       - Set binarize=False in SignaturePreprocessorLight
       - Test if discrimination improves
       
    2. SHORT-TERM: Retrain with minimal preprocessing
       - Just grayscale + resize
       - No CLAHE, no binarization, no cropping
       
    3. LONG-TERM: Implement banking-grade pipeline
       - Dual-stream (raw + normalized)
       - On-the-fly pair generation
       - Writer-disjoint splits
    """)

if __name__ == "__main__":
    main()

