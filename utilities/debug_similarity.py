#!/usr/bin/env python3
"""
Debug script to analyze the high similarity issue
"""
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path

def main():
    print("="*70)
    print("DEBUGGING HIGH SIMILARITY ISSUE")
    print("="*70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # 1. Check FCN weights structure
    print("\n" + "="*70)
    print("1. ANALYZING FCN WEIGHTS FILE")
    print("="*70)

    fcn_path = '../weights/signet_fcn_trained.pth'
    if Path(fcn_path).exists():
        checkpoint = torch.load(fcn_path, map_location='cpu', weights_only=False)
        print(f"   File exists: {fcn_path}")
        print(f"   Type: {type(checkpoint)}")

        if isinstance(checkpoint, dict):
            print(f"   Keys: {list(checkpoint.keys())}")
            if 'epoch' in checkpoint:
                print(f"   Trained epochs: {checkpoint['epoch']}")
            if 'train_loss' in checkpoint:
                print(f"   Final train loss: {checkpoint['train_loss']:.6f}")
            if 'val_loss' in checkpoint:
                print(f"   Final val loss: {checkpoint['val_loss']:.6f}")

            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                state_dict = checkpoint

            print(f"\n   State dict keys:")
            for k in state_dict.keys():
                print(f"      {k}: {state_dict[k].shape}")

            # Check if FCN architecture
            has_fcn = any('fc_conv' in k for k in state_dict.keys())
            has_fixed = any('encoder.fc1' in k or 'encoder.fc2' in k for k in state_dict.keys())
            print(f"\n   Architecture analysis:")
            print(f"      Has FCN layers (fc_conv): {has_fcn}")
            print(f"      Has Fixed layers (fc1/fc2): {has_fixed}")

            if has_fixed and not has_fcn:
                print("\n   ⚠️  WARNING: This is a FIXED model checkpoint, not FCN!")
                print("   The FCN model is loading with PARTIAL/RANDOM weights!")
    else:
        print(f"   ⚠️  File not found: {fcn_path}")

    # 2. Test FCN model with random initialization
    print("\n" + "="*70)
    print("2. TESTING FCN MODEL (RANDOM INIT)")
    print("="*70)

    from inksure.core import SiameseNetworkFCN

    model = SiameseNetworkFCN(embedding_dim=128)
    model.to(device)
    model.eval()

    with torch.no_grad():
        # Test with very different inputs
        x_black = torch.zeros(1, 1, 200, 300).to(device)
        x_white = torch.ones(1, 1, 200, 300).to(device)
        x_random = torch.randn(1, 1, 200, 300).to(device)

        emb_black = model.get_embedding(x_black)
        emb_white = model.get_embedding(x_white)
        emb_random = model.get_embedding(x_random)

        sim_bw = F.cosine_similarity(emb_black, emb_white).item()
        sim_br = F.cosine_similarity(emb_black, emb_random).item()
        sim_wr = F.cosine_similarity(emb_white, emb_random).item()

        print(f"   Random init model:")
        print(f"   Black vs White: {sim_bw:.4f}")
        print(f"   Black vs Random: {sim_br:.4f}")
        print(f"   White vs Random: {sim_wr:.4f}")

        print(f"\n   Embedding stats (black):")
        print(f"   Mean: {emb_black.mean().item():.4f}, Std: {emb_black.std().item():.4f}")
        print(f"   Min: {emb_black.min().item():.4f}, Max: {emb_black.max().item():.4f}")

    # 3. Test Fixed model (which was properly trained)
    print("\n" + "="*70)
    print("3. TESTING FIXED MODEL (TRAINED WEIGHTS)")
    print("="*70)

    from inksure.core import load_model

    fixed_model = load_model(
        weights_path='../weights/signet_paper_trained.pth',
        embedding_dim=128,
        input_size=(155, 220),
        device=device
    )
    fixed_model.eval()

    with torch.no_grad():
        # Test with same-sized inputs (155x220)
        x_black = torch.zeros(1, 1, 155, 220).to(device)
        x_white = torch.ones(1, 1, 155, 220).to(device)
        x_random = torch.randn(1, 1, 155, 220).to(device)

        emb_black = fixed_model.get_embedding(x_black)
        emb_white = fixed_model.get_embedding(x_white)
        emb_random = fixed_model.get_embedding(x_random)

        sim_bw = F.cosine_similarity(emb_black, emb_white).item()
        sim_br = F.cosine_similarity(emb_black, emb_random).item()
        sim_wr = F.cosine_similarity(emb_white, emb_random).item()

        print(f"   Trained fixed model:")
        print(f"   Black vs White: {sim_bw:.4f}")
        print(f"   Black vs Random: {sim_br:.4f}")
        print(f"   White vs Random: {sim_wr:.4f}")

    # 4. Root cause analysis
    print("\n" + "="*70)
    print("4. ROOT CAUSE ANALYSIS")
    print("="*70)

    print("""
   The issue is likely one of these:
   
   1. FCN weights file contains FIXED model architecture weights
      → FCN model loads only conv layers, FC layers are RANDOM
      → Solution: Train FCN model from scratch with: 
        python train.py --model-type fcn --epochs 30
   
   2. Model collapsed during training (outputs constant embeddings)
      → Check if all embeddings are nearly identical
      → Solution: Increase contrastive margin, adjust learning rate
   
   3. Preprocessing removes too much information
      → Binarization might make all signatures look similar
      → Solution: Try with binarize=False
    """)

    print("="*70)
    print("RECOMMENDATION: Train FCN model from scratch!")
    print("="*70)
    print("""
   Run:
   python train.py --model-type fcn --epochs 30 --save-path weights/signet_fcn_new.pth
   
   Or with higher embedding dim:
   Edit config/config.yaml and set embedding_dim: 256
   Then train again.
    """)

if __name__ == "__main__":
    main()

