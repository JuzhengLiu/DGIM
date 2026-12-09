"""Frozen directory-disjoint BIT selection and clean/low-light paired scoring."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tools.score_training_epochs import atomic_json, query_card
from tools.teacher_sweep import read_yaml, write_yaml


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

STRESS = {'view':1, 'gamma':2.0, 'gain':0.55}


def verify_protocol(manifest):
    if fingerprint(manifest['pairs']) != manifest['sha256'] or manifest['stress'] != STRESS:
        raise ValueError('Held-out pairs or the frozen low-light transform changed')
    signature = fingerprint({'pairs':manifest['pairs'], 'stress':manifest['stress']})
    if manifest.get('protocol_sha256', signature) != signature:
        raise ValueError('Held-out protocol digest changed')
    return signature


def build_manifest(train_root, subset, output):
    import cv2
    from src.datasets.bit_pairs import enumerate_training_pairs

    root, output = Path(train_root), Path(output)
    if output.exists():
        data = read_yaml(output)
        if data['training_sha256'] != subset['selection_sha256']:
            raise ValueError('Selection manifest differs from the frozen directory split')
        protocol = verify_protocol(data)
        if 'protocol_sha256' not in data:
            data['protocol_sha256'] = protocol
            write_yaml(output, data)
        return data
    by_folder = defaultdict(list)
    for pair in enumerate_training_pairs(root):
        target = Path(pair['image1_path']).relative_to(root)
        by_folder[target.parent.as_posix()].append(target.as_posix())
    used = {Path(t).parent.as_posix() for t in subset['targets']}
    def identities(folder):
        ids = set()
        for stem in ('00','00_'):
            path = next(p for p in (root/folder).iterdir() if p.stem == stem and p.suffix.lower() == '.png')
            image = cv2.cvtColor(cv2.imread(str(path),cv2.IMREAD_COLOR),cv2.COLOR_BGR2GRAY)
            ids.add(hashlib.sha256(image.tobytes()).hexdigest())
        return ids
    seen = set()
    for folder in sorted(used):
        seen.update(identities(folder))
    selected = []
    for folder in sorted(set(by_folder)-used):
        ids = identities(folder)
        if ids.isdisjoint(seen):
            selected.extend(sorted(by_folder[folder]))
            seen.update(ids)
    if len(selected) != 135 or len({Path(t).parent for t in selected}) != 15:
        raise ValueError(f'Expected 15 held-out reference directories / 135 pairs, found {len(selected)} pairs')
    data = {'training_sha256':subset['selection_sha256'], 'sha256':fingerprint(selected),
            'stress':STRESS, 'pairs':selected}
    data['protocol_sha256'] = verify_protocol(data)
    write_yaml(output,data)
    return data


def paired_changes(candidate, reference):
    if candidate.keys() != reference.keys():
        raise ValueError('Paired endpoints must have identical image-pair keys')
    def count(keys):
        result = dict(both_success=0,gained=0,lost=0,both_failed=0,fewer_than20=0,wrong_with_enough=0)
        for key in keys:
            c, r = candidate[key], reference[key]
            ok, before = c['correct_5px'] >= 20, r['correct_5px'] >= 20
            name = ('both_success' if before else 'gained') if ok else ('lost' if before else 'both_failed')
            result[name] += 1
            if not ok:
                result['fewer_than20' if c['matches'] < 20 else 'wrong_with_enough'] += 1
        return result
    groups = defaultdict(list)
    for key in candidate:groups[str(Path(key).parent)].append(key)
    return {**count(candidate),'by_reference':{g:count(keys) for g,keys in groups.items()}}


def summarize_selection(rows):
    import numpy as np
    groups = defaultdict(list)
    for key,r in rows.items():groups[str(Path(key).parent)].append(r)
    fields = ('pre','ncm','sr','rmse_px','pre_1px','coarse_recall')
    def summarize(rr):
        hits, gt = sum(r['coarse_hits'] for r in rr),sum(r['coarse_gt'] for r in rr)
        return dict(pre=float(np.mean([r['correct_5px']/max(1,r['matches']) for r in rr])),
                    ncm=float(np.mean([r['correct_5px'] for r in rr])),
                    sr=float(np.mean([r['correct_5px'] >= 20 for r in rr])),
                    rmse_px=float(np.mean([r['rmse_px'] for r in rr])),
                    pre_1px=float(np.mean([r['correct_1px']/max(1,r['matches']) for r in rr])),
                    coarse_recall=hits/max(1,gt))
    dirs = {g:summarize(rr) for g,rr in groups.items()}
    return {**{k:float(np.mean([r[k] for r in dirs.values()])) for k in fields},
            'pairs':len(rows),'successes':sum(r['correct_5px'] >= 20 for r in rows.values()),
            'pair_average':summarize(list(rows.values())),'per_reference':dirs,'per_pair':rows}


def worker(checkpoint, manifest, root, output, limit=None):
    import numpy as np
    import torch
    from src.datasets.preprocessing import read_clean_gray
    from src.utils.checkpoint import load_matcher
    from tools.score_repvgg_ablation import matching_diagnostics, pair_metrics
    from src.utils.reproducibility import configure_determinism
    configure_determinism()
    torch.cuda.set_per_process_memory_fraction(4.0e9/torch.cuda.get_device_properties(0).total_memory)
    m = read_yaml(manifest)
    protocol = verify_protocol(m)
    rows = m['pairs'] if limit is None else m['pairs'][::max(1,len(m['pairs'])//limit)][:limit]
    model = load_matcher(checkpoint,'cuda:0',half=True)
    pairs = {'clean':{},'stress':{}}
    with torch.inference_mode():
        for key in rows:
            target = Path(root)/key
            batch = {'count_fine_windows':True}
            for i,p in enumerate((target.with_name('00'+target.suffix),target)):
                image,mask,scale = read_clean_gray(str(p),512,8,True)
                batch[f'image{i}'] = image[None].cuda().half()
                batch[f'mask{i}'] = mask[None,::8,::8].cuda()
                batch[f'scale{i}'] = scale[None].cuda()
            truth = np.loadtxt(target.with_suffix('.txt'))
            d0 = np.diag([*batch['scale0'][0].cpu().tolist(),1])
            d1 = np.diag([*batch['scale1'][0].cpu().tolist(),1])
            grid_truth = np.linalg.solve(d1,truth@d0)
            for condition in pairs:
                b = dict(batch)
                if condition == 'stress':
                    b['image1'] = (batch['image1'].float().pow(m['stress']['gamma'])*m['stress']['gain']).half()
                model(b)
                diag = matching_diagnostics(b,grid_truth,model.coarse_matching.thr)
                _,_,_,rmse = pair_metrics(*[b[k].double().cpu().numpy() for k in ('mkpts0_f','mkpts1_f','mconf_f')],truth,diag)
                pairs[condition][key] = {**diag,'rmse_px':rmse}
                del b
    atomic_json(output,{'manifest_sha256':m['sha256'],'protocol_sha256':protocol,'checkpoint':str(checkpoint),
                        'checkpoint_mtime_ns':Path(checkpoint).stat().st_mtime_ns,
                        **{k:summarize_selection(v) for k,v in pairs.items()}})


def score_selection(checkpoint, manifest, paths, gpu, output):
    from tools.board_budget import run_limited
    output = Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=query_card('--query-gpu=uuid',gpu),CUDA_DEVICE_ORDER='PCI_BUS_ID')
    cmd = [sys.executable,__file__,'--checkpoint',str(checkpoint),'--manifest',str(manifest),
           '--root',str(paths['train_data_root']),'--output',str(output)]
    with output.with_suffix('.txt').open('a') as log:
        run_limited(cmd,REPO,env,log,gpu,28.85)
    return json.loads(output.read_text(encoding='utf8'))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','manifest','root','output'):p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--limit',type=int,help='calibration only')
    a=p.parse_args()
    worker(a.checkpoint,a.manifest,a.root,a.output,a.limit)
