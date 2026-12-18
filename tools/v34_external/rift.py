"""RIFT (TIP 2020), the authors' no-rotation demo, before geometric filtering.

Li, Hu & Ai, https://github.com/LJY-RS/RIFT-multimodal-image-matching
revision 7ea830e2f13cc3c226f975fe9e98b7666a8f26fb. This implementation
uses OpenCV FAST-9 on the normalized maximum moment image, torch FFT,
integral histograms and nearest neighbours. No learned parameters.

Phase congruency follows Peter Kovesi's phasecong3 and lowpassfilter.
Copyright (c) 1996-2010 Peter Kovesi
Centre for Exploration Targeting, The University of Western Australia

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

The Software is provided "as is", without warranty of any kind.
"""
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _filters(device):
    freq = torch.fft.fftfreq(512, device=device)
    y, x = torch.meshgrid(freq, freq, indexing="ij")
    radius = torch.hypot(x, y)
    radius[0, 0] = 1.
    lowpass = 1. / (1. + (radius / .45).pow(30))
    lowpass[0, 0] = 0.
    wavelength = 3. * 1.6 ** torch.arange(4, device=device, dtype=torch.float32)
    radial = torch.log(radius * wavelength[:, None, None])
    radial = torch.exp(-.5 * (radial / math.log(.75)).square()) * lowpass
    angles = torch.arange(6, device=device, dtype=torch.float32)[:, None, None] * (math.pi / 6.)
    delta = torch.atan2(-y, x) - angles
    spread = torch.atan2(delta.sin(), delta.cos()).abs().mul(3.).clamp_max(math.pi)
    filters = .5 * (1. + spread.cos()[:, None]) * radial
    return filters, angles


def _phase(gray, filters, angles):
    # [orientation, frequency, row, column]
    eo = torch.fft.ifft2(torch.fft.fft2(gray) * filters)
    amplitude = eo.abs()
    total = amplitude.sum(1)
    vector = eo.sum(1)
    unit = vector / (vector.abs() + 1.e-4)
    aligned = eo * unit.conj()[:, None]
    energy = (aligned.real - aligned.imag.abs()).sum(1)
    # MATLAB median for the even number of samples in the finest band.
    finest = amplitude[:, 0].flatten(1)
    median = .5 * (finest.median(1).values - (-finest).median(1).values)
    tau = median / math.sqrt(math.log(4)) * sum(1.6 ** -i for i in range(4))
    threshold = tau * (math.sqrt(math.pi / 2.) + math.sqrt((4. - math.pi) / 2.))
    width = (total / (amplitude.amax(1) + 1.e-4) - 1.) / 3.
    weight = torch.sigmoid(3. * (width - .5))
    pc = (energy - threshold[:, None, None]).relu() * weight / total.clamp_min(1.e-12)
    x, y = pc * angles.cos(), pc * angles.sin()
    xx, yy = x.square().sum(0) / 3., y.square().sum(0) / 3.
    xy = (x * y).sum(0) * (4. / 6.)
    moment = .5 * (xx + yy + torch.hypot(xy, xx - yy) + 1.e-4)
    moment = (moment - moment.amin()) / (moment.amax() - moment.amin()).clamp_min(1.e-12)
    return (moment * 255.).round().byte().cpu().numpy(), total.argmax(0)


def _describe(mim, points):
    # MATLAB uses both endpoints, hence a nominal 96-pixel window covers 97.
    # Cumulative cell boundaries are round((0:6) * 97/6), ties rounded up.
    bins = torch.arange(6, device=mim.device)[:, None, None]
    plane = (mim[None] == bins).float()
    integral = F.pad(plane.cumsum(-1).cumsum(-2), (1, 0, 1, 0))
    cuts = points.new_tensor([0, 16, 32, 49, 65, 81, 97])
    x, y = (points[:, :, None] - 48 + cuts).unbind(1)
    samples = integral[:, y[:, :, None], x[:, None, :]]
    hist = samples.diff(dim=-1).diff(dim=-2)
    hist = hist.permute(1, 0, 3, 2).reshape(len(points), 216)
    return F.normalize(hist, dim=1)


def build(base, device):
    filters, angles = _filters(device)
    fast = cv2.FastFeatureDetector_create(threshold=13, nonmaxSuppression=True,
                                          type=cv2.FAST_FEATURE_DETECTOR_TYPE_9_16)

    def features(gray):
        if gray.shape != (512, 512):
            gray = cv2.resize(gray, (512, 512), interpolation=cv2.INTER_LINEAR)
        image = torch.as_tensor(np.ascontiguousarray(gray), dtype=torch.float32, device=device)
        moment, mim = _phase(image, filters, angles)
        candidates = sorted(fast.detect(moment, None), key=lambda k: -k.response)[:5000]
        pixels = [(int(k.pt[0]), int(k.pt[1])) for k in candidates
                  if 48 <= k.pt[0] < 464 and 48 <= k.pt[1] < 464]
        xy = torch.tensor(pixels, dtype=torch.long, device=device).reshape(-1, 2)
        return xy, _describe(mim, xy)

    @torch.inference_mode()
    def infer(gray0, gray1):
        xy0, desc0 = features(gray0)
        xy1, desc1 = features(gray1)
        if not len(xy0) or not len(xy1):
            return (np.empty((0, 2), np.float32), np.empty((0, 2), np.float32),
                    np.empty(0, np.float32))
        # MaxRatio=1, MatchThreshold=100. With L2-normalized descriptors,
        # maximizing the dot product minimizes squared descriptor distance.
        score, ids = (desc0 @ desc1.T).max(dim=1)
        # As in RIFT_demo.m, retain the first occurrence of each target.
        _, keep = np.unique(ids.cpu().numpy(), return_index=True)
        keep = torch.as_tensor(keep, device=device)
        keep = keep[torch.argsort(score[keep], descending=True, stable=True)]
        def original(xy, gray):
            return (xy.float().cpu().numpy() + .5) * (np.array(gray.shape[::-1], np.float32) / 512.) - .5
        return original(xy0[keep], gray0), original(xy1[ids[keep]], gray1), score[keep].clamp(0., 1.).cpu().numpy()

    return torch.nn.Module(), infer
