"""
Test to verify all critical imports work correctly
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

def test_preprocessing_import():
    """Test that preprocessing module imports without errors"""
    try:
        from inksure.core.preprocessing_verification import SigNetPreprocessor
        print("✓ Successfully imported SigNetPreprocessor")

        # Test instantiation
        preprocessor = SigNetPreprocessor()
        print("✓ Successfully instantiated SigNetPreprocessor")

        return True
    except Exception as e:
        print(f"✗ Error importing preprocessing: {e}")
        return False

def test_verification_engine_import():
    """Test that verification engine imports without errors"""
    try:
        from inksure.core import VerificationEngine
        print("✓ Successfully imported VerificationEngine")

        # Test instantiation
        engine = VerificationEngine()
        print("✓ Successfully instantiated VerificationEngine")

        return True
    except Exception as e:
        print(f"✗ Error importing verification engine: {e}")
        return False

def test_model_import():
    """Test that model imports without errors"""
    try:
        from inksure.core import SiameseNetwork
        print("✓ Successfully imported SiameseNetwork")
        return True
    except Exception as e:
        print(f"✗ Error importing model: {e}")
        return False

if __name__ == "__main__":
    print("Running startup tests...\n")

    results = []
    results.append(("Preprocessing", test_preprocessing_import()))
    results.append(("Verification Engine", test_verification_engine_import()))
    results.append(("Model", test_model_import()))

    print("\n" + "="*50)
    print("Test Results:")
    print("="*50)

    all_passed = True
    for name, passed in results:
        status = "PASSED" if passed else "FAILED"
        print(f"{name}: {status}")
        if not passed:
            all_passed = False

    print("="*50)

    if all_passed:
        print("\n✓ All startup tests passed!")
        sys.exit(0)
    else:
        print("\n✗ Some tests failed!")
        sys.exit(1)

