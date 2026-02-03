"""
Integration test to verify the preprocessing pipeline works end-to-end
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from inksure.core.preprocessing_verification import SigNetPreprocessor
import numpy as np
import base64
from PIL import Image
import io

def create_test_image():
    """Create a simple test signature image"""
    # Create a simple black on white signature-like image
    img = Image.new('RGB', (600, 150), color='white')
    pixels = img.load()

    # Draw a simple signature shape (diagonal line)
    for i in range(100, 500):
        for j in range(max(0, i//3 - 5), min(150, i//3 + 5)):
            pixels[i, j] = (0, 0, 0)

    return img

def test_preprocessing_pipeline():
    """Test the full preprocessing pipeline"""
    print("Creating test signature image...")
    test_img = create_test_image()

    # Convert to base64
    buffer = io.BytesIO()
    test_img.save(buffer, format='PNG')
    img_bytes = buffer.getvalue()
    img_base64 = base64.b64encode(img_bytes).decode('utf-8')

    print("Initializing preprocessor...")
    preprocessor = SigNetPreprocessor()

    try:
        print("Running preprocessing pipeline...")
        processed = preprocessor.preprocess(img_base64)

        print(f"✓ Preprocessing successful!")
        print(f"  - Output shape: {processed.shape}")
        print(f"  - Output dtype: {processed.dtype}")
        print(f"  - Value range: [{processed.min():.4f}, {processed.max():.4f}]")

        # Verify expected output - SigNet uses (155, 220) by default
        assert len(processed.shape) == 2, f"Expected 2D array, got {len(processed.shape)}D"
        assert processed.shape[0] == 155, f"Expected height 155, got {processed.shape[0]}"
        assert processed.shape[3] == 600, f"Expected width 600, got {processed.shape[3]}"

        print("\n✓ All validation checks passed!")
        return True

    except Exception as e:
        print(f"\n✗ Preprocessing failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("="*50)
    print("Integration Test: Preprocessing Pipeline")
    print("="*50 + "\n")

    success = test_preprocessing_pipeline()

    print("\n" + "="*50)
    if success:
        print("✓ Integration test PASSED")
    else:
        print("✗ Integration test FAILED")
    print("="*50)

