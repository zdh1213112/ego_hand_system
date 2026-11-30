"""Decide whether to try bounded anchor calibration and which pass to retain."""

import json

import numpy as np

MIN_KEEP_RATIO = 0.25
MIN_KEEP_FRAMES = 48
MIN_SHARED_FRACTION = 0.40
MAX_MEDIAN_MM = 2.0


def measure(directory):
    summary = json.loads((directory / "summary.json").read_text())
    hands = {}
    times = []
    for hand, values in summary["hands"].items():
        with np.load(directory / "final" / f"{hand}_pilot.npz") as fit:
            times.append(set(map(int, fit["pair_indices"])))
        count = len(times[-1])
        assert values["kept"] == count
        hands[hand] = {
            "input_frames": values["frames"],
            "kept_frames": count,
            "keep_ratio": count / max(1, values["frames"]),
            "marker_median_mm": values.get("median_marker_after_mm"),
        }
    shared = len(set.intersection(*times)) if times else 0
    weakest = min(map(len, times), default=0)
    return {"hands": hands, "shared_frames": shared, "shared_fraction": shared / max(1, weakest)}


def reasons(measurement):
    hands = measurement["hands"]
    triggers = []
    for hand, hand_fit in hands.items():
        if hand_fit["kept_frames"] < min(MIN_KEEP_FRAMES, hand_fit["input_frames"]):
            triggers.append(f"{hand}:few_valid_frames")
        if hand_fit["keep_ratio"] < MIN_KEEP_RATIO:
            triggers.append(f"{hand}:low_pass_rate")
        residual = hand_fit["marker_median_mm"]
        if residual is None or residual > MAX_MEDIAN_MM:
            triggers.append(f"{hand}:marker_residual")
    if len(hands) > 1 and measurement["shared_fraction"] < MIN_SHARED_FRACTION:
        triggers.append("insufficient_shared_fraction")
    return triggers


def rank(measurement):
    """Protect exportable coexistence, then the least-supported hand."""
    hands = list(measurement["hands"].values())
    ratios = [hand["keep_ratio"] for hand in hands]
    residuals = [hand["marker_median_mm"] for hand in hands]
    return (
        measurement["shared_frames"] > 0,
        min(ratios, default=0),
        sum(ratios),
        measurement["shared_fraction"],
        measurement["shared_frames"],
        -max((r if r is not None else float("inf") for r in residuals), default=float("inf")),
    )


def report(path, before, recovery, triggers, selected):
    data = dict(
        thresholds=dict(min_keep_ratio=MIN_KEEP_RATIO, min_keep_frames=MIN_KEEP_FRAMES,
                        min_shared_fraction=MIN_SHARED_FRACTION, max_median_mm=MAX_MEDIAN_MM),
        order=["any_shared_frame", "weakest_hand_pass_rate", "sum_hand_pass_rates",
               "shared_fraction", "shared_frames", "smaller_worst_hand_marker_median"],
        selected=selected,
        triggers=triggers,
        initial=before,
        recovery=recovery,
    )
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
