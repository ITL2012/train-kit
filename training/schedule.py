"""LR schedules: WSD (default), WSD with cosine decay, full cosine.

WSD = warmup -> stable -> decay. The Tot-360M run reported WSD beating its
earlier cosine baseline at 2.84B tokens, so WSD is the kit default.
Batch ramp (batch scheduling, [128]) is honored via accum_at().
"""
from __future__ import annotations

import math
from typing import Tuple


def schedule_bounds(total_steps: int, warmup_frac: float, decay_frac: float):
    warmup = max(1, int(total_steps * warmup_frac))
    decay = max(1, int(total_steps * decay_frac))
    return warmup, decay


def lr_at(step: int, peak_lr: float, schedule: str, total_steps: int,
          warmup_frac: float = 0.02, decay_frac: float = 0.5,
          min_lr_frac: float = 0.1) -> Tuple[float, str]:
    warmup, decay = schedule_bounds(total_steps, warmup_frac, decay_frac)
    min_lr = peak_lr * min_lr_frac
    if step < warmup:
        return peak_lr * (step + 1) / warmup, "warmup"

    if schedule == "cosine":
        # pure cosine from end of warmup to 0
        d = (step - warmup) / max(1, (total_steps - warmup))
        if d >= 1.0:
            return min_lr, "done"
        return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * d)), "decay"

    stable_end = total_steps - decay
    if step < stable_end:
        return peak_lr, "stable"
    d = (step - stable_end) / decay
    if d >= 1.0:
        return min_lr, "done"
    if schedule == "wsd_cos":
        return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * d)), "decay"
    return min_lr + (peak_lr - min_lr) * (1.0 - d), "decay"   # wsd: linear decay


def accum_at(step: int, target_accum: int, ramp_steps: int) -> int:
    """Batch ramp: grad-accum ramps 1 -> target over ramp_steps, then holds."""
    if ramp_steps <= 0:
        return target_accum
    if step >= ramp_steps:
        return target_accum
    return max(1, min(target_accum, int(math.ceil(target_accum * (step + 1) / ramp_steps))))