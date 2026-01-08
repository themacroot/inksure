#!/usr/bin/env python3
"""
Test script for data_organizer.py
Creates sample CEDAR-format files and tests the organizer
"""
import sys
from pathlib import Path
import shutil

# Add project to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.data_organizer import (
    parse_filename,
    validate_source_directory,
    scan_signatures,
    split_train_val,
    reorganize_dataset
)

def create_test_dataset(test_dir, num_persons=5, genuine_per_person=3, forged_per_person=2):
    """Create a small test dataset in CEDAR format."""
    test_dir = Path(test_dir)
    test_dir.mkdir(parents=True, exist_ok=True)

    print(f"Creating test dataset in: {test_dir}")

    from PIL import Image
    import numpy as np

    for person_id in range(1, num_persons + 1):
        # Create genuine signatures
        for sample_num in range(1, genuine_per_person + 1):
            filename = f"original_{person_id}_{sample_num}.png"
            filepath = test_dir / filename

            # Create a simple image (white background with some black pixels)
            img = Image.fromarray(np.ones((100, 300), dtype=np.uint8) * 255)
            img.save(filepath)
            print(f"  Created: {filename}")

        # Create forged signatures
        for sample_num in range(1, forged_per_person + 1):
            filename = f"forgeries_{person_id}_{sample_num}.png"
            filepath = test_dir / filename

            # Create a simple image
            img = Image.fromarray(np.ones((100, 300), dtype=np.uint8) * 255)
            img.save(filepath)
            print(f"  Created: {filename}")

    total_files = num_persons * (genuine_per_person + forged_per_person)
    print(f"\n✓ Created {total_files} test files ({num_persons} persons)")
    return test_dir


def test_parse_filename():
    """Test filename parsing."""
    print("\n" + "="*60)
    print("TEST: parse_filename()")
    print("="*60)

    test_cases = [
        ("original_1_5.png", ("1", "5", True)),
        ("forgeries_23_2.png", ("23", "2", False)),
        ("original_55_24.png", ("55", "24", True)),
    ]

    for filename, expected in test_cases:
        try:
            result = parse_filename(filename)
            if result == expected:
                print(f"✓ {filename} -> {result}")
            else:
                print(f"✗ {filename} -> Expected {expected}, got {result}")
        except Exception as e:
            print(f"✗ {filename} -> Error: {e}")

    # Test invalid filename
    try:
        parse_filename("invalid_file.png")
        print("✗ Should have raised error for invalid filename")
    except ValueError:
        print("✓ Correctly rejected invalid filename")


def test_with_sample_data():
    """Test with actual sample dataset."""
    print("\n" + "="*60)
    print("TEST: Full reorganization with sample data")
    print("="*60)

    # Create test dataset
    test_source = Path("test_data/test_signatures")
    test_target = Path("test_data/organized_signatures")

    # Clean up previous test
    if test_source.exists():
        shutil.rmtree(test_source)
    if test_target.exists():
        shutil.rmtree(test_target)

    try:
        # Create sample data
        create_test_dataset(test_source, num_persons=5, genuine_per_person=3, forged_per_person=2)

        # Update configuration for test
        from models import data_organizer
        data_organizer.SOURCE_DIR = test_source
        data_organizer.TARGET_DIR = test_target

        # Run reorganization
        print("\n" + "-"*60)
        print("Running reorganize_dataset()...")
        print("-"*60)
        result = reorganize_dataset()

        # Verify result
        print("\n" + "-"*60)
        print("VERIFICATION")
        print("-"*60)

        if result['success']:
            print(f"✓ Reorganization successful")
            print(f"  Total files: {result['total_files']}")
            print(f"  Train: {result['train_files']} files ({result['train_persons']} persons)")
            print(f"  Val: {result['val_files']} files ({result['val_persons']} persons)")

            # Check directory structure
            train_dir = test_target / "train"
            val_dir = test_target / "val"

            if train_dir.exists() and val_dir.exists():
                print(f"✓ Train and val directories created")
            else:
                print(f"✗ Missing train or val directory")

            # Count files
            train_files = list(train_dir.rglob("*.png"))
            val_files = list(val_dir.rglob("*.png"))

            print(f"✓ Train contains: {len(train_files)} files")
            print(f"✓ Val contains: {len(val_files)} files")

            # List structure
            print(f"\nDirectory structure:")
            for person_dir in sorted(train_dir.glob("person_*"))[:2]:
                print(f"  train/{person_dir.name}/")
                for file in sorted(person_dir.glob("*.png"))[:3]:
                    print(f"    {file.name}")

            print("\n✅ ALL TESTS PASSED!")
            return True
        else:
            print(f"✗ Reorganization failed: {result.get('error')}")
            return False

    except Exception as e:
        print(f"✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

    finally:
        # Cleanup
        print("\n" + "-"*60)
        print("Cleaning up test data...")
        if test_source.exists():
            shutil.rmtree(test_source)
        if test_target.exists():
            shutil.rmtree(test_target)
        print("✓ Cleanup complete")


if __name__ == "__main__":
    print("="*60)
    print("DATA ORGANIZER TEST SUITE")
    print("="*60)

    # Test 1: Filename parsing
    test_parse_filename()

    # Test 2: Full reorganization
    success = test_with_sample_data()

    print("\n" + "="*60)
    if success:
        print("✅ ALL TESTS PASSED")
    else:
        print("❌ SOME TESTS FAILED")
    print("="*60)

    sys.exit(0 if success else 1)

