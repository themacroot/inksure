"""
Diagnostic test to understand why verification always succeeds
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
from inksure.core import load_model
from inksure.core.preprocessing_verification import SigNetPreprocessor
from inksure.core import VerificationEngine
from PIL import Image
import io
import base64

def create_signature_image(seed=None):
    """Create a random signature-like image"""
    if seed is not None:
        np.random.seed(seed)

    img = Image.new('RGB', (600, 150), color='white')
    pixels = img.load()

    # Draw random lines
    for i in range(50, 550):
        y = 75 + int(20 * np.sin(i / 30 + (seed or 0) * 10))
        for dy in range(-3, 4):
            if 0 <= y + dy < 150:
                pixels[i, y + dy] = (0, 0, 0)

    # Convert to base64
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    img_bytes = buffer.getvalue()
    return base64.b64encode(img_bytes).decode('utf-8')

def test_verification_logic():
    """Test the actual verification logic"""
    print("="*70)
    print("VERIFICATION LOGIC DIAGNOSTIC TEST")
    print("="*70)

    # Load model
    print("\n[1] Loading model...")
    model = load_model()
    print(f"    Model type: {type(model)}")
    print(f"    Model in eval mode: {not model.training}")

    # Initialize preprocessor
    print("\n[2] Initializing preprocessor...")
    preprocessor = SigNetPreprocessor(
        target_size=(155, 220),  # SigNet standard size
    )

    # Initialize verification engine
    print("\n[3] Initializing verification engine...")
    engine = VerificationEngine(
        similarity_threshold=0.85,
        manual_review_threshold=0.70
    )
    print(f"    Similarity threshold: {engine.similarity_threshold}")
    print(f"    Manual review threshold: {engine.manual_review_threshold}")

    # Test 1: Same signature (should be VERY similar)
    print("\n" + "="*70)
    print("TEST 1: Same Signature vs Itself (Should ACCEPT)")
    print("="*70)
    sig1_base64 = create_signature_image(seed=42)
    sig1_tensor = preprocessor.preprocess_to_tensor(sig1_base64)
    print(f"DEBUG: sig1_tensor shape = {sig1_tensor.shape}")
    print(f"DEBUG: Expected shape = (1, 1, 155, 220)")

    with torch.no_grad():
        emb1_a = model.get_embedding(sig1_tensor)
        emb1_b = model.get_embedding(sig1_tensor)
        similarity_same = model.calculate_similarity(emb1_a, emb1_b).item()

    print(f"Similarity score: {similarity_same:.4f}")
    print(f"Expected: ~1.0 (identical)")

    result_same = engine.verify(model, emb1_a, [emb1_b])
    print(f"Status: {result_same.status}")
    print(f"Max similarity: {result_same.max_similarity:.4f}")
    print(f"Recommendation: {result_same.recommendation}")

    # Test 2: Very different signatures (should be DISSIMILAR)
    print("\n" + "="*70)
    print("TEST 2: Different Signatures (Should REJECT)")
    print("="*70)
    sig2_base64 = create_signature_image(seed=100)
    sig2_tensor = preprocessor.preprocess_to_tensor(sig2_base64)

    with torch.no_grad():
        emb2 = model.get_embedding(sig2_tensor)
        similarity_diff = model.calculate_similarity(emb1_a, emb2).item()

    print(f"Similarity score: {similarity_diff:.4f}")
    print(f"Expected: <0.70 (very different)")

    result_diff = engine.verify(model, emb1_a, [emb2])
    print(f"Status: {result_diff.status}")
    print(f"Max similarity: {result_diff.max_similarity:.4f}")
    print(f"Recommendation: {result_diff.recommendation}")

    # Test 3: Multiple different signatures
    print("\n" + "="*70)
    print("TEST 3: One Signature vs Multiple Different References")
    print("="*70)

    ref_embeddings = []
    for seed in [100, 200, 300]:
        sig_base64 = create_signature_image(seed=seed)
        sig_tensor = preprocessor.preprocess_to_tensor(sig_base64)
        with torch.no_grad():
            emb = model.get_embedding(sig_tensor)
        ref_embeddings.append(emb)

    with torch.no_grad():
        similarities = [model.calculate_similarity(emb1_a, ref_emb).item()
                       for ref_emb in ref_embeddings]

    print(f"Similarity scores: {[f'{s:.4f}' for s in similarities]}")
    print(f"Max: {max(similarities):.4f}, Avg: {np.mean(similarities):.4f}")

    result_multi = engine.verify(model, emb1_a, ref_embeddings)
    print(f"Status: {result_multi.status}")
    print(f"Max similarity: {result_multi.max_similarity:.4f}")
    print(f"Recommendation: {result_multi.recommendation}")

    # Analysis
    print("\n" + "="*70)
    print("ANALYSIS")
    print("="*70)

    issues = []

    if similarity_same < 0.95:
        issues.append(f"⚠ Same signature similarity is too low ({similarity_same:.4f} < 0.95)")
        issues.append("  This suggests the model might not be properly trained or loaded")

    if similarity_diff > 0.85:
        issues.append(f"⚠ Different signatures too similar ({similarity_diff:.4f} > 0.85)")
        issues.append("  The model is not discriminating between signatures")

    if abs(similarity_same - similarity_diff) < 0.1:
        issues.append(f"⚠ Similarity scores too close ({similarity_same:.4f} vs {similarity_diff:.4f})")
        issues.append("  The model is outputting similar scores for all inputs")
        issues.append("  This indicates the model is using random/untrained weights")

    if result_same.status != "accepted":
        issues.append(f"⚠ Same signature was not accepted (status: {result_same.status})")

    if result_diff.status == "accepted":
        issues.append(f"⚠ Different signature was incorrectly accepted")
        issues.append("  The model cannot distinguish between genuine and forged signatures")

    if issues:
        print("\n❌ ISSUES DETECTED:")
        for issue in issues:
            print(issue)

        print("\n🔧 POSSIBLE CAUSES:")
        print("  1. Model weights are randomly initialized (not trained)")
        print("  2. Model was trained on different input size/format")
        print("  3. Preprocessing is not matching training preprocessing")
        print("  4. Model architecture mismatch with saved weights")

        print("\n💡 SOLUTIONS:")
        print("  1. Check if model loaded successfully (look for 'Model loaded successfully' message)")
        print("  2. Verify model was trained with: python train_model.py")
        print("  3. Check preprocessing matches training preprocessing")
        print("  4. Try training the model if not already done")
    else:
        print("\n✅ ALL TESTS PASSED!")
        print("The verification logic is working correctly.")
        print("The model can distinguish between genuine and forged signatures.")

    return len(issues) == 0

if __name__ == "__main__":
    success = test_verification_logic()
    print("\n" + "="*70)
    if success:
        print("✅ Verification system is working correctly")
    else:
        print("❌ Verification system has issues that need to be fixed")
    print("="*70)

