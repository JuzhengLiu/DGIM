"""Cache final DINOv3 ViT-H+/16 patch features for a fixed BIT pilot manifest."""

import argparse
import hashlib
from pathlib import Path
import sys

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config.paths import load_paths
from src.config.training import load_stage_config
from src.datasets.preprocessing import enumerate_training_pairs, read_clean_gray
from src.teacher.cache import TeacherCache, VITH_MODEL
from src.teacher.vith import extract_last_layer, load_teacher


def selected_images(root, manifest_path):
    selection = yaml.safe_load(manifest_path.read_text(encoding='utf-8'))
    targets = selection['targets']
    checksum = hashlib.sha256('\n'.join(targets).encode()).hexdigest()
    if not targets or len(set(targets)) != len(targets) or checksum != selection['selection_sha256']:
        raise ValueError(f'Invalid target list or signature in {manifest_path}')
    indexed = {Path(p['image1_path']).relative_to(root).as_posix(): p for p in enumerate_training_pairs(root)}
    images = {indexed[t][key] for t in targets for key in ('image0_path', 'image1_path')}
    return sorted(images), checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths', type=Path, help='DGIM paths YML')
    parser.add_argument('--manifest', required=True, type=Path, help='Fixed pilot train.yml')
    parser.add_argument('--source', type=Path, help='Override paths.vith_source_dir')
    parser.add_argument('--weights', type=Path, help='Override paths.vith_checkpoint')
    parser.add_argument('--output', type=Path, help='Defaults to vith16plus_cache beside the pilot manifest')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    paths = load_paths(args.paths)
    source = args.source or Path(paths['vith_source_dir'])
    weights = args.weights or Path(paths['vith_checkpoint'])
    output = args.output or args.manifest.resolve().parent / 'vith16plus_cache'
    dataset = load_stage_config(paths, 'pretrain').DATASET
    resize, df, padding = dataset.MGDPT_IMG_RESIZE, dataset.MGDPT_DF, dataset.MGDPT_IMG_PAD
    root = Path(paths['train_data_root'])
    images, checksum = selected_images(root, args.manifest)
    cache = TeacherCache.create(
        output, root, weights, source / 'dinov3/models/vision_transformer.py',
        len(images), resize, df, padding, model=VITH_MODEL, selection_sha256=checksum,
        expected_checkpoint_prefix='7c1da9a5',
    )
    device = torch.device(args.device)
    teacher = load_teacher(source, weights, device)
    for index, path in enumerate(images, 1):
        image, mask, _ = read_clean_gray(path, resize, df, padding)
        feature, valid = extract_last_layer(teacher, image, mask, device)
        cache.save(path, feature, valid, image, mask)
        if index == 1 or index % 20 == 0 or index == len(images):
            print(f'{index}/{len(images)} images cached', flush=True)
    cache.finish()
    print(f'ViT-H+/16 final-layer pilot cache ready: {cache.directory}')


if __name__ == '__main__':
    main()
