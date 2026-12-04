"""Enumerate paired images and homographies in the released BIT dataset."""

from pathlib import Path

import numpy as np


def enumerate_training_pairs(root_dir):
    """Read the released BIT folder convention, omitting its first pair."""
    pairs = []
    for scene in sorted(Path(root_dir).iterdir()):
        if not scene.is_dir():
            continue
        for scene_pair in sorted(scene.iterdir()):
            if not scene_pair.is_dir():
                continue
            for folder in sorted(scene_pair.iterdir()):
                if not folder.is_dir():
                    continue
                # BIT supplies reference 00, identity target 00_, and numbered
                # distorted PNGs with same-stem homographies. Match names so an
                # unrelated file or extension case cannot shift the labels.
                files = {(p.stem, p.suffix.lower()): p for p in folder.iterdir() if p.is_file()}
                targets = sorted(stem for stem, ext in files
                                 if ext == '.png' and stem.isdecimal() and stem != '00')
                for stem in targets:
                    pairs.append({
                        'image0_path': str(files['00', '.png']),
                        'image1_path': str(files[stem, '.png']),
                        'affine_matrix_path': str(files[stem, '.txt']),
                    })
    # Reproduce the released order without resetting the process-wide RNG.
    np.random.RandomState(42).shuffle(pairs)
    return pairs
