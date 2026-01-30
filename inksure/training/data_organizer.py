"""
Dataset Organizer Utility
Reorganizes signature datasets from various formats to the expected structure

Supports:
- CEDAR dataset format
- Custom formats
"""
import os
import shutil
import random
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
from loguru import logger


class DatasetOrganizer:
    """
    Organizes signature datasets into training/validation splits
    """

    def __init__(
        self,
        source_dir: str,
        target_dir: str,
        train_split: float = 0.8,
        random_seed: int = 42
    ):
        """
        Initialize organizer

        Args:
            source_dir: Path to source dataset
            target_dir: Path to target directory
            train_split: Fraction for training (rest is validation)
            random_seed: Random seed for reproducibility
        """
        self.source_dir = Path(source_dir)
        self.target_dir = Path(target_dir)
        self.train_split = train_split
        self.random_seed = random_seed

        random.seed(random_seed)

    def organize_cedar(
        self,
        genuine_subdir: str = "full_org",
        forged_subdir: str = "full_forg"
    ):
        """
        Organize CEDAR dataset

        CEDAR format:
        - genuine: full_org/original_X_Y.png (X=person ID, Y=sample number)
        - forged: full_forg/forgeries_X_Y.png

        Args:
            genuine_subdir: Subdirectory containing genuine signatures
            forged_subdir: Subdirectory containing forged signatures
        """
        logger.info("Organizing CEDAR dataset...")

        genuine_dir = self.source_dir / genuine_subdir
        forged_dir = self.source_dir / forged_subdir

        if not genuine_dir.exists():
            raise FileNotFoundError(f"Genuine directory not found: {genuine_dir}")
        if not forged_dir.exists():
            raise FileNotFoundError(f"Forged directory not found: {forged_dir}")

        # Scan signatures by person
        signatures = self._scan_cedar_signatures(genuine_dir, forged_dir)

        # Create train/val split
        self._create_split(signatures)

        logger.info("CEDAR dataset organized successfully!")

    def _scan_cedar_signatures(
        self,
        genuine_dir: Path,
        forged_dir: Path
    ) -> Dict[str, Dict[str, List[Path]]]:
        """
        Scan CEDAR signatures and group by person

        Returns:
            Dictionary: {person_id: {'genuine': [paths], 'forged': [paths]}}
        """
        signatures: Dict[str, Dict[str, List[Path]]] = defaultdict(
            lambda: {'genuine': [], 'forged': []}
        )

        # Scan genuine signatures
        for img_path in genuine_dir.glob("*.png"):
            try:
                # Parse: original_X_Y.png
                parts = img_path.stem.split('_')
                if len(parts) >= 2 and parts[0] == 'original':
                    person_id = parts[1]
                    signatures[person_id]['genuine'].append(img_path)
            except Exception as e:
                logger.warning(f"Could not parse: {img_path.name} - {e}")

        # Scan forged signatures
        for img_path in forged_dir.glob("*.png"):
            try:
                # Parse: forgeries_X_Y.png
                parts = img_path.stem.split('_')
                if len(parts) >= 2 and parts[0] == 'forgeries':
                    person_id = parts[1]
                    signatures[person_id]['forged'].append(img_path)
            except Exception as e:
                logger.warning(f"Could not parse: {img_path.name} - {e}")

        logger.info(f"Found {len(signatures)} persons")
        total_genuine = sum(len(s['genuine']) for s in signatures.values())
        total_forged = sum(len(s['forged']) for s in signatures.values())
        logger.info(f"Total genuine: {total_genuine}, Total forged: {total_forged}")

        return dict(signatures)

    def _create_split(
        self,
        signatures: Dict[str, Dict[str, List[Path]]]
    ):
        """
        Create train/validation split and copy files
        """
        # Split persons into train/val
        person_ids = list(signatures.keys())
        random.shuffle(person_ids)

        split_idx = int(len(person_ids) * self.train_split)
        train_persons = person_ids[:split_idx]
        val_persons = person_ids[split_idx:]

        logger.info(f"Train persons: {len(train_persons)}, Val persons: {len(val_persons)}")

        # Create directories
        train_dir = self.target_dir / "train"
        val_dir = self.target_dir / "val"

        train_dir.mkdir(parents=True, exist_ok=True)
        val_dir.mkdir(parents=True, exist_ok=True)

        # Copy files
        for person_id in train_persons:
            self._copy_person_signatures(
                person_id,
                signatures[person_id],
                train_dir
            )

        for person_id in val_persons:
            self._copy_person_signatures(
                person_id,
                signatures[person_id],
                val_dir
            )

    def _copy_person_signatures(
        self,
        person_id: str,
        sigs: Dict[str, List[Path]],
        target_base: Path
    ):
        """Copy signatures for one person to target directory"""
        person_dir = target_base / f"person_{person_id.zfill(3)}"
        person_dir.mkdir(exist_ok=True)

        # Copy genuine signatures
        for i, src_path in enumerate(sorted(sigs['genuine']), 1):
            dst_path = person_dir / f"genuine_{i}.png"
            shutil.copy2(src_path, dst_path)

        # Copy forged signatures
        for i, src_path in enumerate(sorted(sigs['forged']), 1):
            dst_path = person_dir / f"forged_{i}.png"
            shutil.copy2(src_path, dst_path)

    def organize_generic(
        self,
        genuine_pattern: str = "genuine*.png",
        forged_pattern: str = "forged*.png"
    ):
        """
        Organize a generic dataset where signatures are in person directories

        Expected format:
        source/
            person_001/
                genuine_1.png, genuine_2.png, ...
                forged_1.png, forged_2.png, ...
        """
        logger.info("Organizing generic dataset...")

        signatures = {}

        for person_dir in self.source_dir.glob("person_*"):
            person_id = person_dir.name.replace("person_", "")
            signatures[person_id] = {
                'genuine': list(person_dir.glob(genuine_pattern)),
                'forged': list(person_dir.glob(forged_pattern))
            }

        self._create_split(signatures)
        logger.info("Generic dataset organized successfully!")


def organize_dataset(
    source_dir: str,
    target_dir: str,
    dataset_type: str = "cedar",
    train_split: float = 0.8,
    random_seed: int = 42,
    **kwargs
):
    """
    Convenience function to organize a dataset

    Args:
        source_dir: Source dataset path
        target_dir: Target output path
        dataset_type: Type of dataset ('cedar', 'generic')
        train_split: Training split fraction
        random_seed: Random seed
        **kwargs: Additional arguments for specific dataset types
    """
    organizer = DatasetOrganizer(
        source_dir=source_dir,
        target_dir=target_dir,
        train_split=train_split,
        random_seed=random_seed
    )

    if dataset_type.lower() == "cedar":
        organizer.organize_cedar(**kwargs)
    elif dataset_type.lower() == "generic":
        organizer.organize_generic(**kwargs)
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")

