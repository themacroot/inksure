"""
CEDAR Signature Database Organizer
Reorganizes signatures from flat structure to train/val split by person
"""
import os
import shutil
import random
import logging
from pathlib import Path
from datetime import datetime
from collections import defaultdict

# ============================================================
# LOGGING CONFIGURATION
# ============================================================
log_dir = Path("logs")
log_dir.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(
            log_dir / f'data_organizer_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
        ),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================================
# CONFIGURATION
# ============================================================
SOURCE_DIR = Path("resources/signatures/")      # CEDAR dataset location
TARGET_DIR = Path("data/signatures")           # Output directory

# CEDAR subdirectories
GENUINE_SUBDIR = "full_org"                    # Folder with genuine signatures
FORGED_SUBDIR = "full_forg"                    # Folder with forged signatures

TRAIN_SPLIT = 0.8                              # 80% train, 20% val
RANDOM_SEED = 42                               # For reproducibility

# CEDAR filename patterns:
# Genuine: original_X_Y.png (X=person ID, Y=sample number) in full_org/
# Forged:  forgeries_X_Y.png (X=person ID, Y=sample number) in full_forg/
# ============================================================

random.seed(RANDOM_SEED)


def parse_filename(filename):
    """
    Parse CEDAR signature filename.

    Args:
        filename: e.g., "original_1_5.png" or "forgeries_23_2.png"

    Returns:
        tuple: (person_id, sample_num, is_genuine)

    Raises:
        ValueError: If filename format is invalid
    """
    try:
        # Remove .png extension
        name = filename.replace('.png', '')

        # Split by underscore
        parts = name.split('_')

        if len(parts) != 3:
            raise ValueError(f"Expected 3 parts, got {len(parts)}")

        signature_type = parts[0]  # 'original' or 'forgeries'
        person_id = parts[1]        # Person ID (1-55 for CEDAR)
        sample_num = parts[2]       # Sample number

        # Validate signature type
        if signature_type not in ['original', 'forgeries']:
            raise ValueError(f"Unknown signature type: {signature_type}")

        is_genuine = (signature_type == 'original')

        return person_id, sample_num, is_genuine

    except Exception as e:
        raise ValueError(f"Cannot parse filename '{filename}': {e}")


def validate_source_directory(source_dir):
    """
    Validate that source directory exists and contains signature subdirectories.

    Args:
        source_dir: Path to source directory

    Returns:
        bool: True if valid, raises exception otherwise
    """
    logger.info(f"Validating source directory: {source_dir}")

    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    if not source_dir.is_dir():
        raise NotADirectoryError(f"Source path is not a directory: {source_dir}")

    # Check for subdirectories
    genuine_dir = source_dir / GENUINE_SUBDIR
    forged_dir = source_dir / FORGED_SUBDIR

    if not genuine_dir.exists():
        raise FileNotFoundError(
            f"Genuine signatures directory not found: {genuine_dir}\n"
            f"Expected subdirectory: {GENUINE_SUBDIR}/"
        )

    if not forged_dir.exists():
        raise FileNotFoundError(
            f"Forged signatures directory not found: {forged_dir}\n"
            f"Expected subdirectory: {FORGED_SUBDIR}/"
        )

    # Check for PNG files in subdirectories
    genuine_files = list(genuine_dir.glob("*.png"))
    forged_files = list(forged_dir.glob("*.png"))

    if len(genuine_files) == 0:
        raise FileNotFoundError(f"No PNG files found in: {genuine_dir}")

    if len(forged_files) == 0:
        raise FileNotFoundError(f"No PNG files found in: {forged_dir}")

    logger.info(f"✓ Source directory is valid")
    logger.info(f"  - Genuine signatures: {genuine_dir} ({len(genuine_files)} files)")
    logger.info(f"  - Forged signatures: {forged_dir} ({len(forged_files)} files)")

    return True


def scan_signatures(source_dir):
    """
    Scan and categorize all signature files by person from subdirectories.

    Args:
        source_dir: Path to source directory

    Returns:
        dict: {person_id: {'genuine': [files], 'forged': [files]}}
    """
    logger.info("Scanning signature files...")

    # Get paths to subdirectories
    genuine_dir = source_dir / GENUINE_SUBDIR
    forged_dir = source_dir / FORGED_SUBDIR

    # Get all files from both subdirectories
    genuine_files = list(genuine_dir.glob("*.png"))
    forged_files = list(forged_dir.glob("*.png"))

    logger.info(f"Found {len(genuine_files)} files in {GENUINE_SUBDIR}/")
    logger.info(f"Found {len(forged_files)} files in {FORGED_SUBDIR}/")
    logger.info(f"Total PNG files: {len(genuine_files) + len(forged_files)}")

    # Group signatures by person
    person_signatures = defaultdict(lambda: {'genuine': [], 'forged': []})
    skipped_files = []

    # Process genuine signatures
    logger.info(f"Processing genuine signatures from {GENUINE_SUBDIR}/...")
    for file_path in genuine_files:
        try:
            person_id, sample_num, is_genuine = parse_filename(file_path.name)

            if not is_genuine:
                logger.warning(f"File {file_path.name} in {GENUINE_SUBDIR}/ has 'forgeries' prefix")

            person_signatures[person_id]['genuine'].append(file_path)

        except ValueError as e:
            logger.warning(f"Skipping file {file_path.name}: {e}")
            skipped_files.append(file_path.name)

    # Process forged signatures
    logger.info(f"Processing forged signatures from {FORGED_SUBDIR}/...")
    for file_path in forged_files:
        try:
            person_id, sample_num, is_genuine = parse_filename(file_path.name)

            if is_genuine:
                logger.warning(f"File {file_path.name} in {FORGED_SUBDIR}/ has 'original' prefix")

            person_signatures[person_id]['forged'].append(file_path)

        except ValueError as e:
            logger.warning(f"Skipping file {file_path.name}: {e}")
            skipped_files.append(file_path.name)

    # Log statistics
    total_files = len(genuine_files) + len(forged_files)
    logger.info(f"Successfully parsed {total_files - len(skipped_files)} files")
    logger.info(f"Found {len(person_signatures)} unique persons")

    if skipped_files:
        logger.warning(f"Skipped {len(skipped_files)} files due to parsing errors")

    # Detailed statistics
    total_genuine = 0
    total_forged = 0

    for person_id, signatures in person_signatures.items():
        genuine_count = len(signatures['genuine'])
        forged_count = len(signatures['forged'])
        total_genuine += genuine_count
        total_forged += forged_count
        logger.debug(f"Person {person_id}: {genuine_count} genuine, {forged_count} forged")

    logger.info(f"Total genuine signatures: {total_genuine}")
    logger.info(f"Total forged signatures: {total_forged}")
    logger.info(f"Total signatures: {total_genuine + total_forged}")

    return dict(person_signatures)


def split_train_val(person_signatures, train_split=0.8):
    """
    Split persons into train and validation sets.

    Args:
        person_signatures: Dictionary of person signatures
        train_split: Proportion for training (0-1)

    Returns:
        tuple: (train_persons, val_persons)
    """
    logger.info(f"Splitting dataset: {train_split:.0%} train, {(1-train_split):.0%} validation")

    # Get all person IDs and shuffle
    person_ids = sorted(person_signatures.keys())
    random.shuffle(person_ids)

    # Split
    split_idx = int(len(person_ids) * train_split)
    train_persons = person_ids[:split_idx]
    val_persons = person_ids[split_idx:]

    logger.info(f"Train set: {len(train_persons)} persons")
    logger.info(f"Validation set: {len(val_persons)} persons")

    # Log which persons are in each set
    logger.debug(f"Train persons: {sorted(train_persons)}")
    logger.debug(f"Val persons: {sorted(val_persons)}")

    return train_persons, val_persons


def copy_signatures(person_signatures, person_list, split_name, target_dir):
    """
    Copy signature files to organized structure.

    Args:
        person_signatures: Dictionary of person signatures
        person_list: List of person IDs for this split
        split_name: 'train' or 'val'
        target_dir: Target directory path

    Returns:
        dict: Statistics about copied files
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Processing {split_name.upper()} set")
    logger.info(f"{'='*60}")

    split_dir = target_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        'total_files': 0,
        'genuine_files': 0,
        'forged_files': 0,
        'errors': [],
        'persons_processed': 0
    }

    for idx, person_id in enumerate(person_list, 1):
        # Create person directory
        person_dir = split_dir / f"person_{person_id.zfill(3)}"
        person_dir.mkdir(parents=True, exist_ok=True)

        person_stats = {'genuine': 0, 'forged': 0}

        try:
            # Copy genuine signatures
            for i, file_path in enumerate(person_signatures[person_id]['genuine'], 1):
                dest_path = person_dir / f"genuine_{i}.png"
                try:
                    shutil.copy2(file_path, dest_path)
                    person_stats['genuine'] += 1
                    stats['genuine_files'] += 1
                    stats['total_files'] += 1
                except Exception as e:
                    error_msg = f"Error copying {file_path} to {dest_path}: {e}"
                    logger.error(error_msg)
                    stats['errors'].append(error_msg)

            # Copy forged signatures
            for i, file_path in enumerate(person_signatures[person_id]['forged'], 1):
                dest_path = person_dir / f"forged_{i}.png"
                try:
                    shutil.copy2(file_path, dest_path)
                    person_stats['forged'] += 1
                    stats['forged_files'] += 1
                    stats['total_files'] += 1
                except Exception as e:
                    error_msg = f"Error copying {file_path} to {dest_path}: {e}"
                    logger.error(error_msg)
                    stats['errors'].append(error_msg)

            stats['persons_processed'] += 1
            logger.debug(
                f"[{split_name}] Person {person_id}: "
                f"{person_stats['genuine']} genuine + {person_stats['forged']} forged"
            )

            # Progress update every 10 persons
            if idx % 10 == 0 or idx == len(person_list):
                logger.info(
                    f"[{split_name}] Progress: {idx}/{len(person_list)} persons "
                    f"({idx/len(person_list)*100:.1f}%)"
                )

        except Exception as e:
            error_msg = f"Error processing person {person_id}: {e}"
            logger.error(error_msg, exc_info=True)
            stats['errors'].append(error_msg)

    # Log split summary
    logger.info(f"\n[{split_name}] Summary:")
    logger.info(f"  Persons processed: {stats['persons_processed']}")
    logger.info(f"  Total files: {stats['total_files']}")
    logger.info(f"  Genuine: {stats['genuine_files']}")
    logger.info(f"  Forged: {stats['forged_files']}")

    if stats['errors']:
        logger.warning(f"  Errors: {len(stats['errors'])}")

    return stats


def reorganize_dataset():
    """
    Main function to reorganize CEDAR signature dataset.

    Returns:
        dict: Statistics about the reorganization process
    """
    logger.info("\n" + "="*60)
    logger.info("CEDAR SIGNATURE DATABASE ORGANIZER")
    logger.info("="*60)
    logger.info(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Source: {SOURCE_DIR}")
    logger.info(f"Target: {TARGET_DIR}")
    logger.info(f"Train/Val split: {TRAIN_SPLIT:.0%}/{(1-TRAIN_SPLIT):.0%}")
    logger.info(f"Random seed: {RANDOM_SEED}")

    try:
        # Step 1: Validate source
        validate_source_directory(SOURCE_DIR)

        # Step 2: Scan and categorize signatures
        person_signatures = scan_signatures(SOURCE_DIR)

        # Step 3: Split into train/val
        train_persons, val_persons = split_train_val(person_signatures, TRAIN_SPLIT)

        # Step 4: Create target directory
        TARGET_DIR.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created target directory: {TARGET_DIR}")

        # Step 5: Copy train set
        train_stats = copy_signatures(
            person_signatures,
            train_persons,
            'train',
            TARGET_DIR
        )

        # Step 6: Copy validation set
        val_stats = copy_signatures(
            person_signatures,
            val_persons,
            'val',
            TARGET_DIR
        )

        # Step 7: Final summary
        total_files = train_stats['total_files'] + val_stats['total_files']
        total_errors = len(train_stats['errors']) + len(val_stats['errors'])

        logger.info("\n" + "="*60)
        logger.info("REORGANIZATION COMPLETE!")
        logger.info("="*60)
        logger.info(f"Total files copied: {total_files}")
        logger.info(f"  Train: {train_stats['total_files']} files ({len(train_persons)} persons)")
        logger.info(f"  Val: {val_stats['total_files']} files ({len(val_persons)} persons)")
        logger.info(f"Output directory: {TARGET_DIR.absolute()}")

        if total_errors > 0:
            logger.warning(f"\n⚠ Completed with {total_errors} errors")
            logger.warning("Check log file for details")
        else:
            logger.info("\n✔ All files processed successfully!")

        logger.info(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("="*60)

        return {
            'success': True,
            'total_files': total_files,
            'train_files': train_stats['total_files'],
            'val_files': val_stats['total_files'],
            'train_persons': len(train_persons),
            'val_persons': len(val_persons),
            'errors': total_errors,
            'target_dir': str(TARGET_DIR.absolute())
        }

    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        return {
            'success': False,
            'error': str(e)
        }


def print_summary(result):
    """Print user-friendly summary to console."""
    print("\n" + "="*60)

    if result['success']:
        print("✔ DATASET REORGANIZATION COMPLETE!")
        print("="*60)
        print(f"📁 Output Directory: {result['target_dir']}")
        print(f"📊 Total Files: {result['total_files']}")
        print(f"   └─ Train: {result['train_files']} files ({result['train_persons']} persons)")
        print(f"   └─ Val: {result['val_files']} files ({result['val_persons']} persons)")

        if result['errors'] > 0:
            print(f"\n⚠ Warning: {result['errors']} errors occurred")
            print("   Check the log file in 'logs/' directory")

        print("\n📋 Directory Structure:")
        print(f"   {result['target_dir']}/")
        print(f"   ├── train/")
        print(f"   │   ├── person_001/")
        print(f"   │   │   ├── genuine_1.png")
        print(f"   │   │   ├── genuine_2.png")
        print(f"   │   │   └── forged_1.png")
        print(f"   │   ├── person_002/")
        print(f"   │   └── ...")
        print(f"   └── val/")
        print(f"       └── ...")

    else:
        print("❌ REORGANIZATION FAILED!")
        print("="*60)
        print(f"Error: {result['error']}")
        print("\nCheck the log file in 'logs/' directory for details")

    print("="*60)


if __name__ == "__main__":
    print("\n" + "="*60)
    print("CEDAR Signature Database Organizer")
    print("="*60)
    print(f"Source: {SOURCE_DIR}")
    print(f"Target: {TARGET_DIR}")
    print("\nStarting reorganization...\n")

    result = reorganize_dataset()
    print_summary(result)

    # Exit with appropriate code
    exit(0 if result['success'] else 1)

