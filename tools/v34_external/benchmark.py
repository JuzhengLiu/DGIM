"""Batch-one public experiments. Run one model in each worker process."""
import argparse
from collections import defaultdict
import io
import json
import os
from pathlib import Path, PurePosixPath
import random
import sys
import time
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from .models import HALF, SPARSE, build, paths, METHODS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.score_repvgg_ablation import pair_metrics, summarize

LABEL = {
    'RIFT': 'RIFT Python port (FAST + MIM)', 'D2-Net': 'd2_tf single scale + mutual NN',
    'SP+LG': 'SuperPoint 2048 + superpoint_lightglue', 'SP+MINIMALG':'SuperPoint 2048 + minima_lightglue',
    'D13':'A3 P20 / D13 F6', 'D13_256': 'Z256 P20 / F6', 'DGIM':'author dgim_512.ckpt',
    'SwinMatcher':'swinmatcher_512.ckpt', 'MIFTr':'miftr_full_tune.ckpt',
    'MatchFormer':'outdoor-large-LA.ckpt', 'LoFTR':'outdoor_ot.ckpt, Sinkhorn',
    'ELoFTR':'eloftr_outdoor.ckpt, full', 'XoFTR':'weights_xoftr_640.ckpt',
    'MINIMALoFTR':'minima_loftr.ckpt', 'MINIMAELoFTR':'minima_eloftr.ckpt', 'MINIMAXoFTR':'minima_xoftr.ckpt',
    'JamMa':'jamma.ckpt', 'SLiM':'megadepth_19epochs.ckpt',
    'TraqPoint':'traqpoint_best.pth + dual softmax', 'CRFT':'CRFT_OSdataset.ckpt, 64x64 flow grid',
}


def read_pair(z, p):
    def gray(name):
        bgr = cv2.imdecode(np.frombuffer(z.read(str(name)), np.uint8), cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    return gray(p.parent/'00.PNG'),gray(p.with_suffix('.PNG')),np.load(io.BytesIO(z.read(str(p))),allow_pickle=False)


def write_json(dest, data):
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding='utf8')
    tmp.replace(dest)


def benchmark(args):
    out = args.output / args.method
    out.mkdir(exist_ok=True, parents=True)
    random.seed(66)
    np.random.seed(66)
    torch.manual_seed(66)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    cv2.setNumThreads(1)
    device = 'cuda:0'
    model,infer = build(args.method,args.base,device)
    report = dict(method=args.method, category='Sparse' if args.method in SPARSE else
                  'Dense' if args.method=='CRFT' else 'Semi-Dense',
                  size=256 if args.method=='D13_256' else 512, params=sum(p.numel() for p in model.parameters()),
                  device=torch.cuda.get_device_name(), batch=1, weights=LABEL[args.method],
                  precision='FP16' if args.method in HALF else 'FP32',
                  protocol='B1, gray arrays to CPU xy+score, incl. resize and H2D/D2H, no file I/O or RANSAC')
    with ZipFile(paths(args.base)['archive']) as archive:
        truth = sorted(PurePosixPath(n) for n in archive.namelist() if n.endswith('.npy'))
        if len(truth)!=890:
            raise ValueError(f'Expected 890 image pairs, got {len(truth)}')
        if args.mode == 'timing':
            idx = np.random.default_rng(66).choice(len(truth),size=args.warmup+args.repeats,replace=False)
            pairs = [read_pair(archive,truth[i])[:2] for i in idx]
            ms=[]
            for i, (a,b) in enumerate(pairs):
                torch.cuda.synchronize()
                start=time.perf_counter()
                infer(a,b)
                torch.cuda.synchronize()
                if i>=args.warmup:
                    ms.append((time.perf_counter()-start)*1000)
            report.update(warmup=args.warmup,repeats=args.repeats,ms=float(np.mean(ms)),
                          median_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)),samples_ms=ms)
        else:
            groups=defaultdict(list)
            if args.mode=='smoke':
                scenes={}
                for p in truth:
                    scenes.setdefault(p.parts[-4:-2],p)
                truth=list(scenes.values())
            if args.mode=='case':
                truth=[PurePosixPath(args.pair)]
            rows={}
            start=time.monotonic()
            for n,p in enumerate(truth,1):
                a,b,H=read_pair(archive,p)
                x,y,c=infer(a,b)
                if not all(np.isfinite(w).all() for w in (x,y,c)):
                    raise ValueError(f'non-finite output on {p}')
                r=pair_metrics(x.astype(np.float64),y.astype(np.float64),c,H)
                ds,sc=p.parts[-4:-2]
                rows[str(p)]=[len(c),*r]
                for k in (f'{ds}/{sc}',f'{ds}/ALL','ALL/ALL'):
                    groups[k].append(r)
                if args.mode=='case' or str(p)==args.pair:
                    np.savez_compressed(out/'case.npz',x=x,y=y,c=c,H=H,a=a,b=b,path=str(p))
                if n%100==0:
                    print(f'{args.method} {n}/{len(truth)} {time.monotonic()-start:.1f}s',flush=True)
            report.update(groups={k:summarize(v) for k,v in groups.items()},seconds=time.monotonic()-start)
            if args.mode=='score':
                write_json(out/'pairs.json',rows)
    report.update(reserved_GB=torch.cuda.max_memory_reserved()/1e9,allocated_GB=torch.cuda.max_memory_allocated()/1e9)
    write_json(out/(args.mode+'.json'),report)
    print(args.method,args.mode,report.get('groups',{}).get('ALL/ALL'),report.get('ms'),report['reserved_GB'],flush=True)


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--method',choices=(*METHODS,'D13_256'),required=True)
    cli.add_argument('--mode',choices=['smoke','timing','score','case'],required=True)
    cli.add_argument('--memory-fraction',type=float,default=.35)
    cli.add_argument('--pair')
    cli.add_argument('--warmup',type=int,default=20)
    cli.add_argument('--repeats',type=int,default=100)
    benchmark(cli.parse_args())
