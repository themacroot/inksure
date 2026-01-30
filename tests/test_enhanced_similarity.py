#!/usr/bin/env python3
"""
Test enhanced DaGAM-Trans similarity head to verify it can break the 0.693 deadlock.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from inksure.core.dagam_trans import DaGAMClassifier

def test_enhanced_similarity():
    """Test that enhanced similarity head produces stronger logits."""
    print("🧪 Testing Enhanced Similarity Head")

    # Create model
    model = DaGAMClassifier(model_size="small")
    model.eval()

    # Create test data
    B = 8
    test_sig = torch.randn(B, 1, 224, 224)
    ref_sig = torch.randn(B, 1, 224, 224)

    with torch.no_grad():
        logits = model(test_sig, ref_sig)
        probs = F.softmax(logits, dim=1)

    # Check logit statistics
    logit_range = logits.abs().max().item()
    logit_std = logits.std().item()
    logit_mean_abs = logits.abs().mean().item()

    # Check probability deviation from 0.5 (coin flip)
    prob_deviation = (probs - 0.5).abs().mean().item()

    print(f"Logit range: {logit_range:.4f}")
    print(f"Logit std: {logit_std:.4f}")
    print(f"Logit mean abs: {logit_mean_abs:.4f}")
    print(f"Prob deviation from 0.5: {prob_deviation:.4f}")

    # Test with identical inputs (should be more confident about genuine)
    with torch.no_grad():
        identical_logits = model(test_sig, test_sig)  # Same signature
        identical_probs = F.softmax(identical_logits, dim=1)

    genuine_confidence = identical_probs[:, 1].mean().item()  # Prob of genuine class
    print(f"Genuine confidence for identical sigs: {genuine_confidence:.4f}")

    # Test with very different inputs (should be less confident)
    different_sig = torch.randn(B, 1, 224, 224)
    with torch.no_grad():
        diff_logits = model(test_sig, different_sig)
        diff_probs = F.softmax(diff_logits, dim=1)

    diff_genuine_confidence = diff_probs[:, 1].mean().item()
    print(f"Genuine confidence for different sigs: {diff_genuine_confidence:.4f}")

    # Check if model can distinguish (even randomly initialized)
    confidence_diff = abs(genuine_confidence - diff_genuine_confidence)
    print(f"Confidence difference: {confidence_diff:.4f}")

    print("\n✅ Enhanced Similarity Features:")
    # Test similarity feature computation
    test_feat = model.encoder(test_sig[:2])
    ref_feat = model.encoder(ref_sig[:2])
    sim_features = model._compute_similarity_features(test_feat, ref_feat)
    print(f"Similarity features shape: {sim_features.shape}")
    print(f"Similarity features range: [{sim_features.min():.3f}, {sim_features.max():.3f}]")

    # Check if features have reasonable variance
    sim_std = sim_features.std().item()
    print(f"Similarity features std: {sim_std:.4f}")

    if logit_range > 0.1 and confidence_diff > 0.01:
        print("\n🎉 SUCCESS: Enhanced similarity head shows stronger signals!")
        return True
    else:
        print("\n❌ Still weak signals. May need more training or different approach.")
        return False

if __name__ == "__main__":
    test_enhanced_similarity()
