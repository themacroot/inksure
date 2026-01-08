"""
Diagnostic script to test signature verification and embedding separation
Tests if the model can distinguish between different signatures
"""
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from models.siamese_model import load_model
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

def load_and_preprocess_image(image_path: str) -> torch.Tensor:
    """Load and preprocess a signature image"""
    img = Image.open(image_path).convert('L')  # Grayscale
    img = img.resize((220, 155))  # SigNet size (width, height)
    img_array = np.array(img).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    return img_tensor

def test_model_discrimination(model, device):
    """Test if model can discriminate between different signatures"""

    print("="*80)
    print("MODEL DISCRIMINATION TEST")
    print("="*80)

    # Find some test signatures from different people
    data_dir = Path("data/signatures/train")

    if not data_dir.exists():
        print(f"Error: {data_dir} not found")
        return

    person_dirs = list(data_dir.glob("person_*"))[:3]  # Get first 3 people

    if len(person_dirs) < 2:
        print("Need at least 2 different people for testing")
        return

    results = []

    print(f"\nTesting with {len(person_dirs)} different people\n")

    # Test 1: Same person, different genuine signatures (should be HIGH similarity)
    person1_dir = person_dirs[0]
    genuine_files = list(person1_dir.glob("genuine_*.png"))[:2]

    if len(genuine_files) >= 2:
        print(f"Test 1: Same person ({person1_dir.name}), different genuine signatures")
        img1 = load_and_preprocess_image(genuine_files[0]).to(device)
        img2 = load_and_preprocess_image(genuine_files[1]).to(device)

        with torch.no_grad():
            emb1, emb2, distance = model(img1, img2)
            cosine_sim = F.cosine_similarity(emb1, emb2, dim=1).item()

        print(f"  File 1: {genuine_files[0].name}")
        print(f"  File 2: {genuine_files[1].name}")
        print(f"  Euclidean Distance: {distance.item():.4f}")
        print(f"  Cosine Similarity: {cosine_sim:.4f}")
        print(f"  Expected: HIGH similarity (>0.85)")
        print(f"  Result: {'✓ PASS' if cosine_sim > 0.85 else '✗ FAIL'}")

        results.append({
            'test': 'Same person (genuine-genuine)',
            'expected': 'high',
            'similarity': cosine_sim,
            'distance': distance.item(),
            'pass': cosine_sim > 0.85
        })

    # Test 2: Different people (should be LOW similarity)
    print(f"\nTest 2: Different people")
    person1_genuine = list(person_dirs[0].glob("genuine_*.png"))[0]
    person2_genuine = list(person_dirs[1].glob("genuine_*.png"))[0]

    img1 = load_and_preprocess_image(person1_genuine).to(device)
    img2 = load_and_preprocess_image(person2_genuine).to(device)

    with torch.no_grad():
        emb1, emb2, distance = model(img1, img2)
        cosine_sim = F.cosine_similarity(emb1, emb2, dim=1).item()

    print(f"  Person 1: {person_dirs[0].name} - {person1_genuine.name}")
    print(f"  Person 2: {person_dirs[1].name} - {person2_genuine.name}")
    print(f"  Euclidean Distance: {distance.item():.4f}")
    print(f"  Cosine Similarity: {cosine_sim:.4f}")
    print(f"  Expected: LOW similarity (<0.7)")
    print(f"  Result: {'✓ PASS' if cosine_sim < 0.7 else '✗ FAIL'}")

    results.append({
        'test': 'Different people',
        'expected': 'low',
        'similarity': cosine_sim,
        'distance': distance.item(),
        'pass': cosine_sim < 0.7
    })

    # Test 3: Genuine vs Forged (same person) - should be MEDIUM-LOW similarity
    forged_files = list(person_dirs[0].glob("forged_*.png"))
    if len(forged_files) > 0:
        print(f"\nTest 3: Same person ({person_dirs[0].name}), genuine vs forged")
        genuine_file = list(person_dirs[0].glob("genuine_*.png"))[0]
        forged_file = list(person_dirs[0].glob("forged_*.png"))[0]

        img1 = load_and_preprocess_image(genuine_file).to(device)
        img2 = load_and_preprocess_image(forged_file).to(device)

        with torch.no_grad():
            emb1, emb2, distance = model(img1, img2)
            cosine_sim = F.cosine_similarity(emb1, emb2, dim=1).item()

        print(f"  Genuine: {genuine_file.name}")
        print(f"  Forged: {forged_file.name}")
        print(f"  Euclidean Distance: {distance.item():.4f}")
        print(f"  Cosine Similarity: {cosine_sim:.4f}")
        print(f"  Expected: MEDIUM-LOW similarity (0.5-0.8)")
        print(f"  Result: {'✓ PASS' if 0.5 < cosine_sim < 0.8 else '✗ FAIL (trained model would detect)'}")

        results.append({
            'test': 'Genuine vs Forged',
            'expected': 'medium-low',
            'similarity': cosine_sim,
            'distance': distance.item(),
            'pass': 0.5 < cosine_sim < 0.8
        })

    # Test 4: Check embedding statistics
    print(f"\n" + "="*80)
    print("EMBEDDING STATISTICS")
    print("="*80)

    embeddings = []
    labels = []

    for person_dir in person_dirs[:3]:
        genuine_files = list(person_dir.glob("genuine_*.png"))[:3]
        for gf in genuine_files:
            img = load_and_preprocess_image(gf).to(device)
            with torch.no_grad():
                emb = model.get_embedding(img)
                embeddings.append(emb.cpu().numpy()[0])
                labels.append(person_dir.name)

    embeddings = np.array(embeddings)

    print(f"\nTotal embeddings: {len(embeddings)}")
    print(f"Embedding shape: {embeddings[0].shape}")
    print(f"Embedding statistics:")
    print(f"  Mean: {embeddings.mean():.4f}")
    print(f"  Std: {embeddings.std():.4f}")
    print(f"  Min: {embeddings.min():.4f}")
    print(f"  Max: {embeddings.max():.4f}")
    print(f"  L2 Norm (avg): {np.linalg.norm(embeddings, axis=1).mean():.4f}")

    # Check if embeddings are normalized
    norms = np.linalg.norm(embeddings, axis=1)
    print(f"\nEmbedding norms (should be ~1.0 if L2 normalized):")
    print(f"  Mean: {norms.mean():.4f}")
    print(f"  Std: {norms.std():.4f}")
    print(f"  All close to 1.0: {'✓ YES' if np.allclose(norms, 1.0, atol=0.01) else '✗ NO'}")

    # Compute pairwise distances
    print(f"\n" + "="*80)
    print("PAIRWISE DISTANCE ANALYSIS")
    print("="*80)

    same_person_dists = []
    diff_person_dists = []

    for i in range(len(embeddings)):
        for j in range(i+1, len(embeddings)):
            dist = np.linalg.norm(embeddings[i] - embeddings[j])
            if labels[i] == labels[j]:
                same_person_dists.append(dist)
            else:
                diff_person_dists.append(dist)

    print(f"\nSame person distances (should be SMALL):")
    if same_person_dists:
        print(f"  Mean: {np.mean(same_person_dists):.4f}")
        print(f"  Std: {np.std(same_person_dists):.4f}")
        print(f"  Min: {np.min(same_person_dists):.4f}")
        print(f"  Max: {np.max(same_person_dists):.4f}")

    print(f"\nDifferent person distances (should be LARGE):")
    if diff_person_dists:
        print(f"  Mean: {np.mean(diff_person_dists):.4f}")
        print(f"  Std: {np.std(diff_person_dists):.4f}")
        print(f"  Min: {np.min(diff_person_dists):.4f}")
        print(f"  Max: {np.max(diff_person_dists):.4f}")

    # Check separation
    if same_person_dists and diff_person_dists:
        separation = np.mean(diff_person_dists) - np.mean(same_person_dists)
        print(f"\nSeparation (diff_mean - same_mean): {separation:.4f}")
        print(f"  {'✓ GOOD' if separation > 0.3 else '⚠ POOR - Model may not be trained properly'}")

    # Summary
    print(f"\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)

    passed = sum(1 for r in results if r['pass'])
    total = len(results)

    for r in results:
        status = '✓ PASS' if r['pass'] else '✗ FAIL'
        print(f"{status} - {r['test']}: similarity={r['similarity']:.4f} (expected: {r['expected']})")

    print(f"\nOverall: {passed}/{total} tests passed")

    if passed < total:
        print("\n⚠ WARNING: Model discrimination is poor!")
        print("Possible causes:")
        print("  1. Model is not trained (using random weights)")
        print("  2. Model was trained on different data distribution")
        print("  3. Preprocessing mismatch between training and inference")
        print("  4. Model architecture issue")
        print("\nRecommendation: Train the model on your signature dataset")
    else:
        print("\n✓ Model discrimination looks good!")

    return results


def main():
    print("Loading model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    # Load model
    model = load_model(model_path=None)
    model = model.to(device)
    model.eval()

    # Run discrimination test
    results = test_model_discrimination(model, device)

    print("\n" + "="*80)
    print("DIAGNOSIS COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()

