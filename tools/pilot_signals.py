"""Validate the measured signal from one short training stage before selecting its settings."""

import math
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def read_pilot_signals(event_dir, mode=None):
    events = list(Path(event_dir).rglob("events.out.tfevents.*"))
    if not events:
        raise ValueError(f"No TensorBoard events in pilot stage {event_dir}")
    fields = {}
    for path in sorted(events):
        ea = EventAccumulator(str(path), size_guidance={"scalars":0})
        ea.Reload()
        for tag in ea.Tags()["scalars"]:
            if tag.startswith(("train/epoch_", "guide/")):
                vals = ea.Scalars(tag)
                if any(not math.isfinite(x.value) for x in vals):
                    raise ValueError(f"Non-finite pilot {tag} in {path}")
                for x in vals:
                    if tag not in fields or fields[tag][0] < x.wall_time:
                        fields[tag] = (x.wall_time,float(x.value))
    result = {k:v[1] for k,v in fields.items()}
    for name in ("train/epoch_loss", "train/epoch_loss_match", "train/epoch_loss_teacher"):
        if name not in result:
            raise ValueError(f"Missing pilot scalar {name} in {event_dir}")
    if not mode or mode == "off":
        if any(k.startswith("guide/") and k != "guide/exposure_fraction" for k in result) or result["train/epoch_loss_teacher"] != 0:
            raise ValueError(f"Disabled teacher active in {event_dir}")
        return result
    required = {
        "decision_rank": ("guide/rank_constraints","guide/rank_fraction","train/epoch_loss_teacher"),
        "decision_rank_student": ("guide/rank_constraints","guide/rank_fraction","train/epoch_loss_teacher"),
        "decision_focal": ("guide/usable_fraction","guide/mean_weight_change"),
        "decision_windows": ("guide/trusted_fraction","guide/window_fraction"),
    }.get(mode, ("train/epoch_loss_teacher",))
    for tag in required:
        if result.get(tag,0) <= 0:
            raise ValueError(f"Pilot {mode} has no measured {tag} in {event_dir}")
    return result
