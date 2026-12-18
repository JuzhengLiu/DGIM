"""Pairwise inference with official checkpoints. Each worker builds one method.

The CVPR 2026 additions are TraqPoint + dual-softmax (sparse) and SLiM
(semi-dense). CRFT OS V1.1 is a registration model. Its dense flow is
evaluated at its native 64 x 64 resolution, then mapped to input pixels.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import runpy
import sys
import types
from unittest.mock import patch

import cv2
import numpy as np
import torch
import torch.nn.functional as F


@contextmanager
def _imports(root):
    # Upstream projects all call their own package "src". Preserve the
    # caller's DGIM package and avoid changing upstream files in place.
    saved = {k: v for k, v in sys.modules.items() if k == "src" or k.startswith("src.")}
    for key in saved:
        del sys.modules[key]
    if (root / "src").is_dir():
        package = types.ModuleType("src")
        package.__path__ = [str(root / "src")]
        package.__package__ = "src"
        sys.modules["src"] = package
    cwd = Path.cwd()
    paths = list(sys.path)
    alias = "pytorch_lightning.profiler"
    use_legacy_alias = root.name in {"JamMa", "MIFTr"} and alias not in sys.modules
    try:
        if use_legacy_alias:
            # Both upstream demos predate the Lightning 2.x plural spelling.
            import pytorch_lightning.profilers as profilers
            sys.modules[alias] = profilers
        os.chdir(root)
        sys.path.insert(0, str(root))
        yield
    finally:
        if use_legacy_alias:
            sys.modules.pop(alias, None)
        os.chdir(cwd)
        sys.path[:] = paths
        for key in list(sys.modules):
            if key == "src" or key.startswith("src."):
                del sys.modules[key]
        sys.modules.update(saved)


def _tensor(gray, device, size=512):
    if gray.shape != (size, size):
        gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(np.ascontiguousarray(gray)).to(device, torch.float32)[None, None] / 255.


def _result(xy0, xy1, score, gray0, gray1):
    order = torch.argsort(score, descending=True, stable=True)
    def original(xy, gray):
        scale = xy.new_tensor(gray.shape[::-1]) / 512.
        return ((xy[order].float() + .5) * scale - .5).cpu().numpy()
    return original(xy0, gray0), original(xy1, gray1), score[order].float().cpu().numpy()


def _jamma(root, device):
    sys.path.insert(0, str(root / "demo"))
    from utlis import JamMa, cfg
    def backbone(url, file_name):
        return torch.load(root / file_name, map_location="cpu", weights_only=True)
    with patch.object(torch.hub, "load_state_dict_from_url", backbone):
        model = JamMa(config=cfg, pretrained=None)
    state = torch.load(root / "jamma.ckpt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["state_dict"], strict=True)
    model.eval().to(device)
    mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]

    @torch.inference_mode()
    def infer(gray0, gray1):
        batch = {f"imagec_{i}": (_tensor(img, device) - mean) / std
                 for i, img in enumerate((gray0, gray1))}
        batch.update({f"mask{i}": torch.ones((1, 64, 64), dtype=torch.bool, device=device)
                      for i in range(2)})
        model(batch)
        return _result(batch["mkpts0_f"], batch["mkpts1_f"], batch["mconf_f"], gray0, gray1)

    return model, infer


def _slim(root, device):
    from src.slim import SLiM
    config = runpy.run_path(str(root / "configs/cfg_outdoor_test.py"))["get_cfg_defaults"]()
    model = SLiM(config.MODEL)
    state = torch.load(root / "ckpt/megadepth_19epochs.ckpt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["state_dict"], strict=True)
    model.eval().to(device)

    @torch.inference_mode()
    def infer(gray0, gray1):
        batch = {"image0": _tensor(gray0, device), "image1": _tensor(gray1, device)}
        model(batch)
        # The public forward returns indices rather than confidence values.
        # Recover its fine-stage dual-softmax before recurrent refinement.
        logits = batch["sim_matrix_f"]
        prob = logits.softmax(1) * logits.softmax(2)
        score = prob[batch["m_idx_it"], batch["i_idx_it"], batch["j_idx_it"]]
        return _result(batch["fine_coord_0"], batch["fine_coord_1"], score, gray0, gray1)

    return model, infer


def _traqpoint(root, device):
    from traqpoint.traqpoint import build as build_traqpoint
    from traqpoint.utils import read_config
    matcher_cls = runpy.run_path(str(root / "traqpoint/matchers/dual_softmax_matcher.py"))["DualSoftmaxMatcher"]
    matcher = matcher_cls(inv_temperature=20, thr=.01)
    cfg = read_config(str(root / "configs/default.yaml"))
    cfg.update(device=str(device), detection_threshold=.2, top_k=4096)
    state = torch.load(root / "traqpoint_best.pth", map_location="cpu", weights_only=True)
    # The released end-to-end checkpoint already contains the complete DINO
    # encoder. Supply those same tensors to the upstream constructor as well.
    prefix = "descriptor.backbone.0.dino."
    backbone = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    original_load = torch.load
    def load(path, *args, **kwargs):
        if str(path).endswith("dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth"):
            return backbone
        return original_load(path, *args, **kwargs)
    with patch.object(torch, "load", load):
        model = build_traqpoint(config=cfg)
    model.load_state_dict(state, strict=True)
    model.eval()  # upstream eval() initializes the soft detector and returns None

    @torch.inference_mode()
    def infer(gray0, gray1):
        items = [model.extract(_tensor(g, device).expand(-1, 3, -1, -1).contiguous())[0]
                 for g in (gray0, gray1)]
        if any(len(item["keypoints"]) == 0 for item in items):
            return (np.empty((0, 2), np.float32), np.empty((0, 2), np.float32),
                    np.empty(0, np.float32))
        return _result(*matcher(*items), gray0, gray1)

    return model, infer


def _crft(root, device):
    # Release V1.1 contains the original Lightning matcher, NOT the D1/F13
    # parameters expected by scripts/unified_os.py. Use its 64-pixel protocol.
    from src.crft import CRFT
    from src.config.default import _CN

    def lower(cfg):
        return {k.lower(): lower(v) for k, v in cfg.items()} if isinstance(cfg, dict) else cfg

    _CN.merge_from_file(str(root / "configs/crft/outdoor/visible_thermal.py"))
    state = torch.load(root / "CRFT_OSdataset.ckpt", map_location="cpu", weights_only=False)
    model = CRFT(config=lower(_CN.CRFT))
    model.load_state_dict(state["state_dict"], strict=True)
    model.to(device).eval()
    axis = torch.arange(64, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1).reshape(-1, 2)

    @torch.inference_mode()
    def infer(gray0, gray1):
        batch = {"image0": _tensor(gray0, device, 64), "image1": _tensor(gray1, device, 64)}
        for i in (0, 1):
            batch[f"mask{i}"] = torch.ones((1, 8, 8), device=device, dtype=torch.bool)
        model(batch)
        target = grid + batch["flow_f_full"][0].permute(1, 2, 0).reshape(-1, 2)
        score = F.interpolate(batch["flow_confidence"], (64, 64), mode="bilinear",
                              align_corners=False).flatten()
        # Each native flow query represents one cell in the 512 benchmark.
        p = (grid + .5) * 8. - .5
        q = (target + .5) * 8. - .5
        inside = ((q >= 0.) & (q < 512.)).all(dim=1)
        return _result(p[inside], q[inside], score[inside], gray0, gray1)

    return model, infer


def build(method, base: Path, device: str):
    root = (Path(base) / "cvpr" / method).resolve()
    loaders = {"JamMa": _jamma, "SLiM": _slim, "TraqPoint": _traqpoint, "CRFT": _crft}
    with _imports(root):
        return loaders[method](root, device)
