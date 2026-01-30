"""
Script to transform RAW signature data into the training data format.

RAW data structure:
  RAW/sign_data/train/XXX/ - genuine signatures for person XXX
  RAW/sign_data/train/XXX_forg/ - forged signatures for person XXX
  RAW/sign_data/test/XXX/ - genuine signatures for person XXX
  RAW/sign_data/test/XXX_forg/ - forged signatures for person XXX

Target data structure:
  data/signatures/train/person_XXX/genuine_N.png
  data/signatures/train/person_XXX/forged_N.png
  data/signatures/val/person_XXX/genuine_N.png
  data/signatures/val/person_XXX/forged_N.png
"""

import os
import shutil
import re
from pathlib import Path
from PIL import Image
from loguru import logger
import argparse


def get_existing_person_ids(data_dir: Path) -> set:
    """Get all existing person IDs from the data directory."""
    person_ids = set()

    for split_dir in ['train', 'val']:
        split_path = data_dir / split_dir
        if split_path.exists():
            for person_dir in split_path.iterdir():
                if person_dir.is_dir() and person_dir.name.startswith('person_'):
                    try:
                        person_id = int(person_dir.name.replace('person_', ''))
                        person_ids.add(person_id)
                    except ValueError:
                        continue

    return person_ids


def get_next_person_id(data_dir: Path) -> int:
    """Get the next available person ID."""
    existing_ids = get_existing_person_ids(data_dir)
    if existing_ids:
        return max(existing_ids) + 1
    return 1


def get_raw_person_folders(raw_dir: Path) -> dict:
    """
    Get all person folders from the RAW directory.
    Returns a dict mapping person ID -> (genuine_folder, forged_folder)
    """
    persons = {}

    for item in raw_dir.iterdir():
        if not item.is_dir():
            continue

        folder_name = item.name

        # Skip Zone.Identifier files
        if 'Zone.Identifier' in folder_name:
            continue

        # Check if it's a forged folder (ends with _forg)
        if folder_name.endswith('_forg'):
            person_id = folder_name[:-5]  # Remove '_forg'
            if person_id not in persons:
                persons[person_id] = {'genuine': None, 'forged': None}
            persons[person_id]['forged'] = item
        else:
            # It's a genuine folder
            person_id = folder_name
            if person_id not in persons:
                persons[person_id] = {'genuine': None, 'forged': None}
            persons[person_id]['genuine'] = item

    return persons


def get_image_files(folder: Path) -> list:
    """Get all image files from a folder, excluding Zone.Identifier files."""
    if folder is None or not folder.exists():
        return []

    image_extensions = {'.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG'}
    images = []

    for item in folder.iterdir():
        if item.is_file() and item.suffix in image_extensions:
            # Skip Zone.Identifier files
            if 'Zone.Identifier' not in item.name:
                images.append(item)

    return sorted(images, key=lambda x: x.name)


def copy_and_rename_images(
    images: list,
    dest_dir: Path,
    prefix: str,
    convert_to_png: bool = True
) -> int:
    """
    Copy images to destination with new naming convention.
    Returns the number of images copied.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for i, img_path in enumerate(images, start=1):
        new_name = f"{prefix}_{i}.png"
        dest_path = dest_dir / new_name

        try:
            if convert_to_png and img_path.suffix.lower() not in ['.png']:
                # Convert to PNG
                img = Image.open(img_path)
                img.save(dest_path, 'PNG')
            else:
                # Just copy
                shutil.copy2(img_path, dest_path)
            count += 1
        except Exception as e:
            logger.warning(f"Failed to copy {img_path}: {e}")

    return count


def transform_raw_data(
    raw_base_dir: Path,
    data_dir: Path,
    split_ratio: float = 0.8,
    dry_run: bool = False
):
    """
    Transform RAW signature data into the training format.

    Args:
        raw_base_dir: Path to RAW/sign_data
        data_dir: Path to data/signatures
        split_ratio: Ratio of data to put in train (rest goes to val)
        dry_run: If True, only print what would be done without copying
    """
    train_raw_dir = raw_base_dir / 'train'
    test_raw_dir = raw_base_dir / 'test'

    # Get existing person IDs
    existing_ids = get_existing_person_ids(data_dir)
    next_id = get_next_person_id(data_dir)

    logger.info(f"Existing person IDs: {sorted(existing_ids)}")
    logger.info(f"Next available person ID: {next_id}")

    # Collect all persons from both train and test raw directories
    all_raw_persons = {}

    if train_raw_dir.exists():
        train_persons = get_raw_person_folders(train_raw_dir)
        for pid, folders in train_persons.items():
            all_raw_persons[f"train_{pid}"] = folders
        logger.info(f"Found {len(train_persons)} persons in raw train directory")

    if test_raw_dir.exists():
        test_persons = get_raw_person_folders(test_raw_dir)
        for pid, folders in test_persons.items():
            all_raw_persons[f"test_{pid}"] = folders
        logger.info(f"Found {len(test_persons)} persons in raw test directory")

    # Determine which raw persons have already been processed
    # We'll check by looking at the raw folder names
    # For now, we'll process all unique persons that don't match existing ones

    # Get unique person IDs from raw data (ignore train/test prefix for matching)
    raw_person_ids = set()
    for key in all_raw_persons.keys():
        # Extract the numeric part
        parts = key.split('_', 1)  # Split on first underscore only
        if len(parts) > 1:
            raw_person_ids.add(parts[1])

    logger.info(f"Unique raw person IDs: {sorted(raw_person_ids, key=lambda x: int(x) if x.isdigit() else x)}")

    # Track new person mappings
    raw_to_new_id = {}
    current_id = next_id

    # Sort raw person IDs numerically if possible
    sorted_raw_ids = sorted(raw_person_ids, key=lambda x: int(x) if x.isdigit() else float('inf'))

    for raw_pid in sorted_raw_ids:
        raw_to_new_id[raw_pid] = current_id
        current_id += 1

    logger.info(f"Mapping {len(raw_to_new_id)} raw persons to new IDs {next_id} - {current_id - 1}")

    # Process each raw person
    total_genuine = 0
    total_forged = 0
    processed_persons = 0

    for raw_pid in sorted_raw_ids:
        new_person_id = raw_to_new_id[raw_pid]
        new_person_name = f"person_{new_person_id:03d}"

        # Collect images from both train and test raw folders
        genuine_images = []
        forged_images = []

        # Check train folder
        train_key = f"train_{raw_pid}"
        if train_key in all_raw_persons:
            folders = all_raw_persons[train_key]
            genuine_images.extend(get_image_files(folders['genuine']))
            forged_images.extend(get_image_files(folders['forged']))

        # Check test folder
        test_key = f"test_{raw_pid}"
        if test_key in all_raw_persons:
            folders = all_raw_persons[test_key]
            genuine_images.extend(get_image_files(folders['genuine']))
            forged_images.extend(get_image_files(folders['forged']))

        if not genuine_images and not forged_images:
            logger.warning(f"Raw person {raw_pid}: No images found, skipping")
            continue

        # Split into train and val
        n_genuine_train = int(len(genuine_images) * split_ratio)
        n_forged_train = int(len(forged_images) * split_ratio)

        genuine_train = genuine_images[:n_genuine_train]
        genuine_val = genuine_images[n_genuine_train:]
        forged_train = forged_images[:n_forged_train]
        forged_val = forged_images[n_forged_train:]

        logger.info(f"Processing {raw_pid} -> {new_person_name}:")
        logger.info(f"  Genuine: {len(genuine_train)} train, {len(genuine_val)} val")
        logger.info(f"  Forged:  {len(forged_train)} train, {len(forged_val)} val")

        if dry_run:
            processed_persons += 1
            total_genuine += len(genuine_images)
            total_forged += len(forged_images)
            continue

        # Copy train images
        train_dest = data_dir / 'train' / new_person_name
        if genuine_train:
            copy_and_rename_images(genuine_train, train_dest, 'genuine')
        if forged_train:
            copy_and_rename_images(forged_train, train_dest, 'forged')

        # Copy val images
        val_dest = data_dir / 'val' / new_person_name
        if genuine_val:
            copy_and_rename_images(genuine_val, val_dest, 'genuine')
        if forged_val:
            copy_and_rename_images(forged_val, val_dest, 'forged')

        processed_persons += 1
        total_genuine += len(genuine_images)
        total_forged += len(forged_images)

    logger.info("=" * 50)
    logger.info(f"Transformation complete!")
    logger.info(f"Processed {processed_persons} persons")
    logger.info(f"Total genuine signatures: {total_genuine}")
    logger.info(f"Total forged signatures: {total_forged}")
    logger.info(f"New person IDs: {next_id} to {current_id - 1}")

    if dry_run:
        logger.info("(DRY RUN - no files were copied)")


def main():
    parser = argparse.ArgumentParser(
        description='Transform RAW signature data into training format'
    )
    parser.add_argument(
        '--raw-dir',
        type=str,
        default='RAW/sign_data',
        help='Path to RAW sign_data directory'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data/signatures',
        help='Path to data/signatures directory'
    )
    parser.add_argument(
        '--split-ratio',
        type=float,
        default=0.8,
        help='Ratio of data for training (default: 0.8)'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Print what would be done without copying files'
    )

    args = parser.parse_args()

    # Get script directory for relative paths
    script_dir = Path(__file__).parent.resolve()

    raw_dir = Path(args.raw_dir)
    if not raw_dir.is_absolute():
        raw_dir = script_dir / raw_dir

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = script_dir / data_dir

    logger.info(f"RAW directory: {raw_dir}")
    logger.info(f"Data directory: {data_dir}")
    logger.info(f"Split ratio: {args.split_ratio}")

    if not raw_dir.exists():
        logger.error(f"RAW directory does not exist: {raw_dir}")
        return 1

    transform_raw_data(
        raw_base_dir=raw_dir,
        data_dir=data_dir,
        split_ratio=args.split_ratio,
        dry_run=args.dry_run
    )

    return 0


if __name__ == '__main__':
    exit(main())

