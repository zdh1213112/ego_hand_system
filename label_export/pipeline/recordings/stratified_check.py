"""Select exact deep-check rows after checking the complete time split and frame index."""
from bisect import bisect_left
from collections import defaultdict
import json

import numpy as np

from recordings.export_selection import full_rows
from stages.fingerprint import digest
from stages.raw_release import lines
from stages.signed import rows, write_json


def validate_index(root):
    index = list(rows(root / "index.jsonl"))
    parts = {}
    split = json.loads((root / "splits.json").read_text())
    keys = [(r["sync_index"], r["camera"], r["side"]) for r in index]
    if len(set(keys)) != len(index) or len({r["index"] for r in index}) != len(index):
        raise ValueError("Duplicate physical exposure or sample id")
    positions = []
    for name in ("train", "val"):
        ids = split["source_positions"][name]
        if any(type(i) is not int or not 0 <= i < len(index) for i in ids):
            raise ValueError(f"Invalid {name} source positions")
        part = list(rows(root / f"{name}.jsonl"))
        if [index[i] for i in ids] != part or not part:
            raise ValueError(f"{name} does not match its source positions")
        for row in part:
            boundary = split["val_starts_at"][row["source_group"]]
            if (row["sync_index"] < boundary) != (name == "train"):
                raise ValueError("Time split changed")
        positions.extend(ids)
        parts[name] = part
    if sorted(positions) != list(range(len(index))):
        raise ValueError("Incomplete or overlapping split")

    images = defaultdict(list)
    for r in index:
        images[r["image"]].append((r["index"], r["label"], r["side"], r["sync_index"], r["camera"]))
    frames = {}
    for frame in rows(root / "frames.jsonl"):
        if frame["image"] in frames or frame["hand_count"] != len(frame["hands"]):
            raise ValueError("Duplicate frame or wrong hand count")
        frames[frame["image"]] = [
            (h["index"], h["label"], h["side"], frame["sync_index"], frame["camera"])
            for h in frame["hands"]
        ]
    if images != frames:
        raise ValueError("Frame annotations differ from the sample index")
    return index, parts


def sample_times(parts, full, abnormalities):
    # Compute gaps on observations before thinning, including gaps that cross the split.
    source = defaultdict(list)
    exported = defaultdict(list)
    selected = set(abnormalities)
    for row in full:
        source[row["camera"], row["side"]].append(row["sync_index"])
    for part in parts.values():
        selected.update(sorted({row["sync_index"] for row in part})[::10])
        for row in part:
            exported[row["camera"], row["side"]].append(row["sync_index"])
    for view, values in exported.items():
        kept = sorted(values)
        original = sorted(source[view])
        for left, right in zip(original, original[1:]):
            if right <= left + 1:
                continue
            after = bisect_left(kept, right)
            if after:
                selected.add(kept[after - 1])
            if after < len(kept):
                selected.add(kept[after])
    return selected


def make_manifest(root):
    index, parts = validate_index(root)
    config = json.loads((root / "records/raw_case.json").read_text())
    group = config["id"]
    screen = json.loads((root / "geometry_input" / group / "decisions/pose_screen.json").read_text())
    anomalous = set(screen["candidates"]) | set(screen["excluded"])
    root_report = root / "legacy_stages/nokov_label_training_20261118" / group / "reference_observed_root/measured_root.json"
    if root_report.is_file():
        for hand in json.loads(root_report.read_text()).values():
            anomalous.update(hand["excluded_sync"])
    with np.load(root / "sequence.npz") as seq:
        unusual = (seq["tip_relaxed"] | seq["isolated_pose"]
                   | (seq["pose_valid"] & (~seq["pass_surface"] | (seq["cuff_points_observed"] < 3))))
        anomalous.update(seq["sync_index"][unusual.any(axis=1)].tolist())
    selected = sample_times(parts, full_rows(root), anomalous)
    result = [r for r in index if r["sync_index"] in selected]
    manifest = root / "step12_deep_check.jsonl"
    lines(manifest, result)
    write_json(root / "step12_sampling.json", {
        "sync_stride": 10, "samples": len(result), "total": len(index), "sha256": digest(manifest),
        "anomaly_syncs": sorted(anomalous), "checked_syncs": sorted({r["sync_index"] for r in result})
    })
    return manifest
