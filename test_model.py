"""
Comprehensive test suite for Siamese Network model
Tests model functionality, embeddings, and discrimination capabilities
"""
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import sys
import argparse
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).parent))

from models.siamese_model import SiameseNetwork, ContrastiveLoss, load_model
from app.models.train import SignaturePairDataset
from PIL import Image


class ModelTester:
    """Test suite for Siamese Network"""

    def __init__(self, model_path: str = None, device: str = None):
        """
        Initialize the model tester

        Args:
            model_path: Path to model checkpoint
            device: Device to run tests on ('cuda' or 'cpu')
        """
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
        print(f"Using device: {self.device}")

        # Load model
        print(f"\nLoading model from: {model_path if model_path else 'default location'}")
        self.model = load_model(model_path=model_path)
        self.model = self.model.to(self.device)
        self.model.eval()

        self.results = {
            'tests_passed': 0,
            'tests_failed': 0,
            'tests_run': []
        }

    def print_header(self, text: str):
        """Print a formatted header"""
        print("\n" + "="*80)
        print(text.center(80))
        print("="*80)

    def print_test(self, name: str, passed: bool, details: str = ""):
        """Print test result"""
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"\n{status} - {name}")
        if details:
            print(f"  {details}")

        if passed:
            self.results['tests_passed'] += 1
        else:
            self.results['tests_failed'] += 1

        self.results['tests_run'].append({
            'name': name,
            'passed': passed,
            'details': details
        })

    def test_model_architecture(self) -> bool:
        """Test 1: Verify model architecture"""
        self.print_header("TEST 1: MODEL ARCHITECTURE")

        try:
            # Check model components
            assert hasattr(self.model, 'encoder'), "Model missing encoder"
            assert hasattr(self.model.encoder, 'conv1'), "Encoder missing conv1"
            assert hasattr(self.model.encoder, 'fc1'), "Encoder missing fc1"
            assert hasattr(self.model.encoder, 'fc2'), "Encoder missing fc2"

            # Check embedding dimension
            assert self.model.embedding_dim == 128, f"Expected embedding_dim=128, got {self.model.embedding_dim}"

            # Count parameters
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

            print(f"Total parameters: {total_params:,}")
            print(f"Trainable parameters: {trainable_params:,}")

            expected_params = 6_461_568  # SigNet paper architecture
            params_match = abs(total_params - expected_params) < 1000  # Allow small variance

            self.print_test(
                "Model Architecture",
                params_match,
                f"Parameters: {total_params:,} (expected: ~{expected_params:,})"
            )

            return params_match

        except AssertionError as e:
            self.print_test("Model Architecture", False, str(e))
            return False

    def test_forward_pass(self) -> bool:
        """Test 2: Test forward pass with dummy data"""
        self.print_header("TEST 2: FORWARD PASS")

        try:
            # Create dummy input
            batch_size = 4
            dummy_img1 = torch.randn(batch_size, 1, 155, 220).to(self.device)
            dummy_img2 = torch.randn(batch_size, 1, 155, 220).to(self.device)

            with torch.no_grad():
                output = self.model(dummy_img1, dummy_img2)

            # Check output format
            assert len(output) == 3, f"Expected 3 outputs, got {len(output)}"

            emb1, emb2, distance = output

            # Check shapes
            assert emb1.shape == (batch_size, 128), f"Expected emb1 shape (4, 128), got {emb1.shape}"
            assert emb2.shape == (batch_size, 128), f"Expected emb2 shape (4, 128), got {emb2.shape}"
            assert distance.shape == (batch_size,), f"Expected distance shape (4,), got {distance.shape}"

            # Check embeddings are normalized
            norms1 = torch.norm(emb1, dim=1)
            norms2 = torch.norm(emb2, dim=1)

            norms_ok = torch.allclose(norms1, torch.ones_like(norms1), atol=0.01) and \
                       torch.allclose(norms2, torch.ones_like(norms2), atol=0.01)

            print(f"Embedding 1 shape: {emb1.shape}")
            print(f"Embedding 2 shape: {emb2.shape}")
            print(f"Distance shape: {distance.shape}")
            print(f"Embedding 1 norms: {norms1.mean():.4f} ± {norms1.std():.4f}")
            print(f"Embedding 2 norms: {norms2.mean():.4f} ± {norms2.std():.4f}")

            self.print_test(
                "Forward Pass",
                norms_ok,
                f"Embeddings L2 normalized: {norms_ok}"
            )

            return norms_ok

        except Exception as e:
            self.print_test("Forward Pass", False, str(e))
            return False

    def test_contrastive_loss(self) -> bool:
        """Test 3: Test contrastive loss function"""
        self.print_header("TEST 3: CONTRASTIVE LOSS")

        try:
            criterion = ContrastiveLoss(margin=1.0)

            # Test case 1: Similar pairs (label=1)
            emb1 = torch.randn(4, 128).to(self.device)
            emb2 = emb1 + torch.randn(4, 128).to(self.device) * 0.1  # Small perturbation
            label_similar = torch.ones(4).to(self.device)

            loss_similar = criterion(emb1, emb2, label_similar)

            # Test case 2: Dissimilar pairs (label=0)
            emb3 = torch.randn(4, 128).to(self.device)
            emb4 = torch.randn(4, 128).to(self.device)
            label_dissimilar = torch.zeros(4).to(self.device)

            loss_dissimilar = criterion(emb3, emb4, label_dissimilar)

            # Check loss values are reasonable
            loss_ok = loss_similar.item() >= 0 and loss_dissimilar.item() >= 0

            print(f"Loss for similar pairs: {loss_similar.item():.4f}")
            print(f"Loss for dissimilar pairs: {loss_dissimilar.item():.4f}")

            self.print_test(
                "Contrastive Loss",
                loss_ok,
                f"Both losses non-negative: {loss_ok}"
            )

            return loss_ok

        except Exception as e:
            self.print_test("Contrastive Loss", False, str(e))
            return False

    def test_discrimination(self, data_dir: str) -> bool:
        """Test 4: Test if model can discriminate between different signatures"""
        self.print_header("TEST 4: DISCRIMINATION CAPABILITY")

        data_path = Path(data_dir)
        if not data_path.exists():
            self.print_test("Discrimination Test", False, f"Data directory not found: {data_dir}")
            return False

        try:
            person_dirs = list(data_path.glob("person_*"))[:3]

            if len(person_dirs) < 2:
                self.print_test("Discrimination Test", False, "Need at least 2 people for testing")
                return False

            # Load sample signatures
            def load_image(path):
                img = Image.open(path).convert('L')
                img = img.resize((220, 155))
                img_array = np.array(img).astype(np.float32) / 255.0
                return torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0).to(self.device)

            # Test 1: Same person
            person1_genuine = list(person_dirs[0].glob("genuine_*.png"))[:2]
            if len(person1_genuine) >= 2:
                img1 = load_image(person1_genuine[0])
                img2 = load_image(person1_genuine[1])

                with torch.no_grad():
                    emb1, emb2, distance = self.model(img1, img2)
                    sim_same = F.cosine_similarity(emb1, emb2, dim=1).item()

                print(f"\nSame person (genuine-genuine):")
                print(f"  Similarity: {sim_same:.4f}")
                print(f"  Distance: {distance.item():.4f}")
            else:
                sim_same = 0.0

            # Test 2: Different people
            person1_img = list(person_dirs[0].glob("genuine_*.png"))[0]
            person2_img = list(person_dirs[1].glob("genuine_*.png"))[0]

            img1 = load_image(person1_img)
            img2 = load_image(person2_img)

            with torch.no_grad():
                emb1, emb2, distance = self.model(img1, img2)
                sim_diff = F.cosine_similarity(emb1, emb2, dim=1).item()

            print(f"\nDifferent people:")
            print(f"  Similarity: {sim_diff:.4f}")
            print(f"  Distance: {distance.item():.4f}")

            # Check separation
            separation = sim_same - sim_diff
            discriminates_well = sim_same > 0.8 and sim_diff < 0.7 and separation > 0.2

            print(f"\nSeparation: {separation:.4f}")
            print(f"Discrimination threshold: 0.2")

            self.print_test(
                "Discrimination Capability",
                discriminates_well,
                f"Same: {sim_same:.3f}, Diff: {sim_diff:.3f}, Sep: {separation:.3f} (need >0.2)"
            )

            return discriminates_well

        except Exception as e:
            self.print_test("Discrimination Test", False, str(e))
            return False

    def test_embedding_consistency(self) -> bool:
        """Test 5: Test if same input produces same embedding"""
        self.print_header("TEST 5: EMBEDDING CONSISTENCY")

        try:
            # Create dummy input
            dummy_img = torch.randn(1, 1, 155, 220).to(self.device)

            embeddings = []
            with torch.no_grad():
                for _ in range(5):
                    emb = self.model.get_embedding(dummy_img)
                    embeddings.append(emb.cpu().numpy())

            embeddings = np.array(embeddings)

            # Check if all embeddings are identical
            std = embeddings.std(axis=0).mean()
            consistent = std < 1e-6

            print(f"Standard deviation across 5 runs: {std:.10f}")
            print(f"Consistency threshold: 1e-6")

            self.print_test(
                "Embedding Consistency",
                consistent,
                f"Std: {std:.2e} (should be ~0)"
            )

            return consistent

        except Exception as e:
            self.print_test("Embedding Consistency", False, str(e))
            return False

    def test_batch_processing(self) -> bool:
        """Test 6: Test if model handles different batch sizes"""
        self.print_header("TEST 6: BATCH PROCESSING")

        try:
            batch_sizes = [1, 4, 16, 32]
            all_passed = True

            for bs in batch_sizes:
                dummy_img1 = torch.randn(bs, 1, 155, 220).to(self.device)
                dummy_img2 = torch.randn(bs, 1, 155, 220).to(self.device)

                with torch.no_grad():
                    emb1, emb2, distance = self.model(dummy_img1, dummy_img2)

                shape_ok = emb1.shape[0] == bs and emb2.shape[0] == bs and distance.shape[0] == bs

                print(f"Batch size {bs:2d}: {'✓' if shape_ok else '✗'} (shapes: {emb1.shape}, {distance.shape})")

                if not shape_ok:
                    all_passed = False

            self.print_test(
                "Batch Processing",
                all_passed,
                "All batch sizes processed correctly" if all_passed else "Some batch sizes failed"
            )

            return all_passed

        except Exception as e:
            self.print_test("Batch Processing", False, str(e))
            return False

    def test_gradient_flow(self) -> bool:
        """Test 7: Test if gradients flow properly during training"""
        self.print_header("TEST 7: GRADIENT FLOW")

        try:
            self.model.train()  # Enable training mode

            # Create dummy data
            img1 = torch.randn(2, 1, 155, 220, requires_grad=True).to(self.device)
            img2 = torch.randn(2, 1, 155, 220, requires_grad=True).to(self.device)
            labels = torch.tensor([1.0, 0.0]).to(self.device)

            # Forward pass
            emb1, emb2, _ = self.model(img1, img2)

            # Compute loss
            criterion = ContrastiveLoss(margin=1.0)
            loss = criterion(emb1, emb2, labels)

            # Backward pass
            loss.backward()

            # Check if gradients exist
            has_gradients = True
            zero_gradients = 0
            total_params = 0

            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    total_params += 1
                    if param.grad.abs().sum() == 0:
                        zero_gradients += 1
                else:
                    has_gradients = False
                    print(f"  ⚠ No gradient for: {name}")

            gradients_ok = has_gradients and (zero_gradients / total_params < 0.1)

            print(f"Parameters with gradients: {total_params}")
            print(f"Parameters with zero gradients: {zero_gradients}")
            print(f"Non-zero gradient ratio: {(total_params - zero_gradients)/total_params:.2%}")

            self.model.eval()  # Back to eval mode

            self.print_test(
                "Gradient Flow",
                gradients_ok,
                f"Gradients flowing properly: {gradients_ok}"
            )

            return gradients_ok

        except Exception as e:
            self.model.eval()
            self.print_test("Gradient Flow", False, str(e))
            return False

    def run_all_tests(self, data_dir: str = None):
        """Run all tests"""
        self.print_header("SIAMESE NETWORK MODEL TEST SUITE")

        print(f"Model: {self.model.__class__.__name__}")
        print(f"Device: {self.device}")
        print(f"Embedding dimension: {self.model.embedding_dim}")

        # Run tests
        self.test_model_architecture()
        self.test_forward_pass()
        self.test_contrastive_loss()
        self.test_embedding_consistency()
        self.test_batch_processing()
        self.test_gradient_flow()

        if data_dir:
            self.test_discrimination(data_dir)
        else:
            print("\n⚠ Skipping discrimination test (no data directory provided)")

        # Print summary
        self.print_header("TEST SUMMARY")

        total_tests = self.results['tests_passed'] + self.results['tests_failed']
        pass_rate = (self.results['tests_passed'] / total_tests * 100) if total_tests > 0 else 0

        print(f"\nTotal tests run: {total_tests}")
        print(f"Tests passed: {self.results['tests_passed']} ✓")
        print(f"Tests failed: {self.results['tests_failed']} ✗")
        print(f"Pass rate: {pass_rate:.1f}%")

        print("\nDetailed Results:")
        for test in self.results['tests_run']:
            status = "✓" if test['passed'] else "✗"
            print(f"  {status} {test['name']}")
            if test['details']:
                print(f"      {test['details']}")

        if self.results['tests_failed'] == 0:
            print("\n" + "🎉 ALL TESTS PASSED! 🎉".center(80))
        else:
            print("\n" + "⚠ SOME TESTS FAILED ⚠".center(80))

        print("="*80)

        return self.results['tests_failed'] == 0


def main():
    parser = argparse.ArgumentParser(description="Test Siamese Network Model")
    parser.add_argument(
        '--model-path',
        type=str,
        default=None,
        help='Path to model checkpoint (default: auto-detect)'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data/signatures/train',
        help='Path to signature data for discrimination test'
    )
    parser.add_argument(
        '--device',
        type=str,
        choices=['cuda', 'cpu', 'auto'],
        default='auto',
        help='Device to run tests on'
    )
    parser.add_argument(
        '--skip-discrimination',
        action='store_true',
        help='Skip discrimination test (useful if no data available)'
    )

    args = parser.parse_args()

    # Setup device
    if args.device == 'auto':
        device = None  # Let tester auto-detect
    else:
        device = args.device

    # Create tester
    tester = ModelTester(model_path=args.model_path, device=device)

    # Run tests
    data_dir = None if args.skip_discrimination else args.data_dir
    success = tester.run_all_tests(data_dir=data_dir)

    # Exit with appropriate code
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()

