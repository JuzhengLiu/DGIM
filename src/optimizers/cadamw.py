"""Cautious AdamW with the per-parameter mask normalization used in GeoAlign."""

import math

import torch
from torch.optim import Optimizer


class CAdamW(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            # Lightning runs the forward and backward passes inside its closure.
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                state = self.state[param]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(param)
                    state["exp_avg_sq"] = torch.zeros_like(param)
                state["step"] += 1
                first, second = state["exp_avg"], state["exp_avg_sq"]
                first.mul_(beta1).add_(grad, alpha=1 - beta1)
                second.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # Keep coordinates where momentum and the current gradient agree.
                # Choose the original small-mask fallback on device, without a CPU sync.
                mask = (first * grad > 0).float()
                fraction = mask.mean()
                mask.div_(torch.where(fraction > 1e-6, fraction, 1.0))

                step = state["step"]
                rate = lr * math.sqrt(1 - beta2 ** step) / (1 - beta1 ** step)
                denom = second.sqrt().add_(group["eps"])
                param.mul_(1 - lr * group["weight_decay"])
                param.addcdiv_(first * mask, denom, value=-rate)
        return loss
