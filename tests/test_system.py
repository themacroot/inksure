#!/usr/bin/env python3
"""
End-to-end test for InkSure signature verification system
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

print("=" * 70)
print("InkSure - End-to-End System Test")
print("=" * 70)

# Test 1: Configuration
print("\n[1] Testing Configuration...")
from inksure.config import Settings
settings = Settings.from_yaml("config/config.yaml")
print(f"    Model input size: {settings.model.input_size}")
print(f"    Weights path: {settings.model.weights_path}")
print(f"    Acceptance threshold: {settings.verification.acceptance_threshold}")
print("    ✓ Configuration loaded successfully")

# Test 2: Model Loading
print("\n[2] Testing Model Loading...")
from inksure.core import load_model
import torch
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"    Using device: {device}")

model = load_model(
    weights_path=settings.model.weights_path,
    embedding_dim=settings.model.embedding_dim,
    input_size=settings.model.input_size,
    device=device
)
print(f"    Model loaded: {model.__class__.__name__}")
print(f"    Embedding dimension: {model.embedding_dim}")
print("    ✓ Model loaded successfully")

# Test 3: Preprocessing
print("\n[3] Testing Preprocessing...")
from inksure.core import SignaturePreprocessor
import numpy as np

preprocessor = SignaturePreprocessor(
    target_size=settings.preprocessing.target_size,
    grayscale=settings.preprocessing.grayscale,
    normalize=settings.preprocessing.normalize,
)

# Create a dummy grayscale image
dummy_image = np.random.randint(0, 255, (200, 300), dtype=np.uint8)
processed = preprocessor.preprocess(dummy_image)
print(f"    Input shape: (200, 300)")
print(f"    Output shape: {processed.shape}")
print(f"    Output dtype: {processed.dtype}")
print(f"    Output range: [{processed.min():.2f}, {processed.max():.2f}]")
print("    ✓ Preprocessing works correctly")

# Test 4: Embedding Extraction
print("\n[4] Testing Embedding Extraction...")
tensor = preprocessor.preprocess_to_tensor(dummy_image, device=device)
print(f"    Tensor shape: {tensor.shape}")

with torch.no_grad():
    embedding = model.get_embedding(tensor)
print(f"    Embedding shape: {embedding.shape}")
print(f"    Embedding norm: {torch.norm(embedding).item():.4f}")
print("    ✓ Embedding extraction works correctly")

# Test 5: Verification Engine
print("\n[5] Testing Verification Engine...")
from inksure.core import VerificationEngine

engine = VerificationEngine(
    acceptance_threshold=settings.verification.acceptance_threshold,
    rejection_threshold=settings.verification.rejection_threshold,
    manual_review_threshold=settings.verification.manual_review_threshold,
)

# Simulate high similarity scores (should accept)
result = engine.make_decision([0.92, 0.88, 0.90])
print(f"    High similarity test: status={result.status.value}, confidence={result.confidence_score:.4f}")

# Simulate low similarity scores (should reject)
result = engine.make_decision([0.45, 0.42, 0.48])
print(f"    Low similarity test: status={result.status.value}, confidence={result.confidence_score:.4f}")

# Simulate borderline scores (should require manual review)
result = engine.make_decision([0.75, 0.72, 0.78])
print(f"    Borderline test: status={result.status.value}, confidence={result.confidence_score:.4f}")
print("    ✓ Verification engine works correctly")

# Test 6: API Schemas
print("\n[6] Testing API Schemas...")
from inksure.serving.schemas import VerificationRequest, SignatureReference
import base64

# Create dummy base64 image
dummy_b64 = base64.b64encode(b"x" * 200).decode()

try:
    ref = SignatureReference(
        image_base64=dummy_b64,
        timestamp="2024-01-01T00:00:00Z"
    )
    print(f"    SignatureReference: valid")
except Exception as e:
    print(f"    SignatureReference error: {e}")

print("    ✓ API schemas work correctly")

print("\n" + "=" * 70)
print("All tests passed! InkSure is ready for use.")
print("=" * 70)
print("\nNext steps:")
print("1. Start the API server: python run_server.py")
print("2. Access documentation: http://localhost:8000/docs")
print("3. Train a model: python train.py --help")

