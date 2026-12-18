"""Build one published matcher per worker, without global 'src' collisions."""
import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np
import torch
import yaml

from . import cvpr

REPO = Path(__file__).resolve().parents[2]
SPARSE = {"RIFT", "D2-Net", "SP+LG", "SP+MINIMALG", "TraqPoint"}
HALF = {"D13", "D13_256", "DGIM", "SwinMatcher", "MIFTr"}
METHODS = ("D13", "DGIM", "SwinMatcher", "LoFTR", "ELoFTR", "SP+LG", "SP+MINIMALG",
           "MINIMALoFTR", "MINIMAELoFTR", "XoFTR", "MINIMAXoFTR", "D2-Net", "MatchFormer",
           "MIFTr", "SLiM", "TraqPoint", "JamMa", "CRFT", "RIFT")


def paths(base):
    with (Path(base) / "resources.yml").open(encoding="utf8") as f:
        return {k: (Path(base) / v).resolve() for k,v in yaml.safe_load(f)["paths"].items()}


def lower(cfg):
    return {k.lower(): lower(v) for k, v in cfg.items()} if isinstance(cfg, dict) else cfg


def tensor(image, device, half=False):
    x = torch.from_numpy(np.ascontiguousarray(image)).float().div_(255)[None, None].to(device)
    return x.half() if half else x


def unpack(batch):
    return tuple(batch[k].detach().float().cpu().numpy()
                 for k in ("mkpts0_f", "mkpts1_f", "mconf_f" if "mconf_f" in batch else "mconf"))


def _glue(method, base, device):
    weights = base / "weights"
    from lightglue import LightGlue, SuperPoint
    with patch.object(torch.hub, "load_state_dict_from_url",
                      lambda url, **kw: torch.load(weights / url.split("/")[-1], map_location="cpu", weights_only=True)):
        sp = SuperPoint(max_num_keypoints=2048, detection_threshold=0.0005)
        lg = LightGlue(features="superpoint")
    if method == "SP+MINIMALG":
        raw = torch.load(weights / 'minima_lightglue.pth', map_location='cpu', weights_only=True)
        for i in range(9):
            for block in ('self_attn','cross_attn'):
                raw = {k.replace(f"{block}.{i}", f"transformers.{i}.{block}"): v for k, v in raw.items()}
        incompatible = lg.load_state_dict(raw, strict=False)
        if any(n in dict(lg.named_parameters()) for n in incompatible.missing_keys):
            raise RuntimeError(incompatible)
    model = torch.nn.ModuleList([sp, lg]).eval().to(device)
    def infer(a, b):
        x, y = [sp.extract(tensor(im, device), resize=None) for im in (a, b)]
        if x["keypoints"].shape[1] == 0 or y["keypoints"].shape[1] == 0:
            return np.empty((0,2)), np.empty((0,2)), np.empty(0)
        z = lg({"image0": x, "image1": y})
        i,j = z["matches"][0].T
        return tuple(q.cpu().numpy() for q in (
            x["keypoints"][0, i], y["keypoints"][0, j], z["matching_scores0"][0, i]))
    return model, infer


def _d2(base, device):
    from lib.model_test import D2Net
    from lib import pyramid
    # The released pyramid computes its positions on CPU. PyTorch 2
    # requires the corresponding descriptor selection indices there too.
    interpolate = pyramid.interpolate_dense_features
    def same_device(*args, **kwargs):
        d, pos, ids = interpolate(*args, **kwargs)
        return d, pos, ids.cpu()
    pyramid.interpolate_dense_features = same_device
    model = D2Net(use_cuda=False)
    model.load_state_dict(torch.load(base / 'weights/d2_tf.pth', map_location='cpu', weights_only=True)['model'])
    model.eval().to(device)
    mean = torch.tensor([103.939, 116.779, 123.68],device=device).view(1,3,1,1)
    def detect(gray):
        img = torch.from_numpy(gray).to(device).float()[None,None] - mean
        k, _, d = pyramid.process_multiscale(img, model, scales=[1])
        return k[:,[1,0]], torch.from_numpy(d).to(device)
    def infer(a,b):
        k0,d0 = detect(a)
        k1,d1 = detect(b)
        if not len(k0) or not len(k1):
            return k0[:0], k1[:0], np.empty(0)
        sim = d0 @ d1.T
        conf, j = sim.max(1)
        i = torch.where(sim.argmax(0)[j] == torch.arange(len(j), device=device))[0]
        return k0[i.cpu().numpy()], k1[j[i].cpu().numpy()], conf[i].cpu().numpy()
    return model, infer


def _dense(name, base, device, cfg):
    weights = base / "weights"
    half = name in HALF
    if name in ("D13","D13_256","DGIM"):
        from src.utils.checkpoint import load_matcher
        from src.utils.reproducibility import configure_determinism
        configure_determinism()
        matcher = load_matcher(cfg[name], device=device, half=half)
    elif name in ("LoFTR", "MINIMALoFTR"):
        from src.loftr import LoFTR, default_cfg
        if name == "LoFTR":
            superglue = cfg["superglue"] / "models/superglue.py"
            key = "src.loftr.utils.superglue"
            spec = importlib.util.spec_from_file_location(key, superglue)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[key] = module
            default_cfg["match_coarse"].update(match_type="sinkhorn", sparse_spvs=False)
            default_cfg["coarse"]["temp_bug_fix"] = False
            file = cfg["loftr"] / "weights/outdoor_ot.ckpt"
        else:
            default_cfg["coarse"]["temp_bug_fix"] = True
            file = weights / "minima_loftr.ckpt"
        matcher = LoFTR(config=default_cfg)
        matcher.load_state_dict(torch.load(file, map_location="cpu", weights_only=True)["state_dict"])
    elif name in ("ELoFTR","MINIMAELoFTR"):
        from src.loftr import LoFTR, full_default_cfg, reparameter
        matcher = LoFTR(config=full_default_cfg)
        file = cfg["eloftr"] / "weights/eloftr_outdoor.ckpt" if name=="ELoFTR" else weights/"minima_eloftr.ckpt"
        matcher.load_state_dict(torch.load(file, map_location="cpu", weights_only=False)["state_dict"])
        matcher = reparameter(matcher.eval())
    elif name in ("XoFTR","MINIMAXoFTR"):
        from src.config.default import get_cfg_defaults
        from src.xoftr import XoFTR
        config = lower(get_cfg_defaults(inference=True))["xoftr"]
        config["match_coarse"]["thr"] = 0.3
        config["fine"]["thr"] = 0.1
        matcher = XoFTR(config=config)
        file = weights / ("weights_xoftr_640.ckpt" if name=="XoFTR" else "minima_xoftr.ckpt")
        matcher.load_state_dict(torch.load(file, map_location="cpu", weights_only=True)["state_dict"])
    elif name == "SwinMatcher":
        from src.swinmatcher import SwinMatcher, default_cfg
        default_cfg["img_size"] = 512
        matcher = SwinMatcher(config=default_cfg)
        matcher.load_state_dict(torch.load(cfg["swin"], map_location="cpu", weights_only=False)["state_dict"])
    elif name == "MIFTr":
        from miftr_demo import MIFTr, cfg as opts
        opts["match_coarse"]["thr"] = 0.1
        opts["fine"]["thr"] = 0.1
        state = torch.load(weights / "miftr_full_tune.ckpt", map_location="cpu", weights_only=False)
        matcher = MIFTr(pretrained=None, config=opts, model_type="full")
        matcher.load_state_dict(state["state_dict"], strict=True)
    elif name == "MatchFormer":
        from config.defaultmf import get_cfg_defaults
        from model.matchformer import Matchformer
        opts = lower(get_cfg_defaults())["matchformer"]
        opts.update(backbone_type="largela", scens="outdoor", resolution=(8,2))
        matcher = Matchformer(config=opts)
        state = torch.load(weights / "outdoor-large-LA.ckpt", map_location="cpu", weights_only=True)
        matcher.load_state_dict({k.removeprefix("matcher."):v for k,v in state.items()})
    else:
        raise KeyError(name)
    matcher.eval().to(device)
    if half:
        matcher.half()
    def infer(a,b):
        prefix = "imagec_" if name == "MIFTr" else "image"
        batch = {prefix + str(i): tensor(im, device, half) for i,im in enumerate((a,b))}
        if name == "D13_256":
            # Keep the exact training scorer's pixel units inside the local gate.
            batch["scale0"] = batch["scale1"] = torch.full((1,2),2.,device=device)
        matcher(batch)
        x,y,c = unpack(batch)
        return (x/2,y/2,c) if name == "D13_256" else (x,y,c)
    return matcher, infer


def build(method, base, device="cuda:0"):
    base = Path(base).resolve()
    cfg = paths(base)
    folders = {"SP+LG": "LightGlue", "SP+MINIMALG": "LightGlue", "D2-Net": "d2-net",
               "LoFTR": cfg["loftr"], "MINIMALoFTR":"LoFTR_minima", "MINIMAXoFTR":"XoFTR",
               "ELoFTR":cfg["eloftr"], "MINIMAELoFTR":cfg["eloftr"]}
    size = 256 if method == "D13_256" else 512
    if method in ("SLiM","TraqPoint","JamMa","CRFT"):
        model, predict = cvpr.build(method, base, device)
    elif method == "RIFT":
        from . import rift
        model, predict = rift.build(base, device)
    else:
        folder = REPO if method in ("DGIM","D13","D13_256") else base / folders.get(method,method)
        with cvpr._imports(folder):
            if method.startswith('SP+'):
                model, predict = _glue(method,base,device)
            elif method == "D2-Net":
                model, predict = _d2(base,device)
            else:
                model, predict = _dense(method,base,device,cfg)
    @torch.inference_mode()
    def infer(gray0, gray1):
        images = [im if im.shape == (size,size) else cv2.resize(im,(size,size),interpolation=cv2.INTER_LINEAR)
                  for im in (gray0,gray1)]
        x,y,c = predict(*images)
        c = np.asarray(c, dtype=np.float32).reshape(-1)
        pts = []
        for p,image in ((x,gray0),(y,gray1)):
            p = np.asarray(p,dtype=np.float32).reshape(-1,2)
            if image.shape != (size,size):
                p = p * (np.asarray(image.shape[::-1],np.float32) / size)
            pts.append(p)
        if len(pts[0]) != len(c) or len(pts[1]) != len(c):
            raise ValueError(f"{method}: score count does not match pair count")
        return pts[0], pts[1], c
    return model, infer
