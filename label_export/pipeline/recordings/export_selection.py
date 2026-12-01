"""Full-exposure evidence and optional thinning of files written by the signed exporter."""
from collections import Counter
import json
import math

import numpy as np


def options(profile):
    config = profile.get('export_frame_selection', {'mode': 'off'})
    if not isinstance(config, dict) or config.get('mode') not in ('off', 'stride', 'motion'):
        raise ValueError('export_frame_selection needs mode off, stride or motion')
    mode = config['mode']
    keys = {'off': set(), 'stride': {'stride'}, 'motion': {'threshold_px'}}[mode]
    if set(config) - {'mode'} - keys:
        raise ValueError(f'Unexpected export_frame_selection parameter for {mode}')
    if mode == 'stride' and (type(config.get('stride')) is not int or config['stride'] < 1):
        raise ValueError('stride must be a positive integer')
    if mode == 'motion':
        threshold = config.get('threshold_px', 5.0)
        if type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold <= 0:
            raise ValueError('threshold_px must be finite and positive')
        config = dict(config, threshold_px=float(threshold))
    sampled = profile.get('step12_stratified_check', False)
    if type(sampled) is not bool:
        raise ValueError('step12_stratified_check must be boolean')
    return {**({'export_frame_selection': config} if mode != 'off' else {}),
            **({'step12_stratified_check': True} if sampled else {})}


def full_rows(root):
    from stages.signed import rows

    config = root / "records/raw_case.json"
    if config.is_file() and options(json.loads(config.read_text())).get("export_frame_selection"):
        return rows(root / "records/full_exposures.jsonl")
    return rows(root / "index.jsonl")


def counts(config, full, retained, hands=()):
    def totals(rows):
        return Counter((row["camera"], row["side"]) for row in rows)

    before, after = totals(full), totals(retained)
    views = set(before)
    views.update((f"camera{camera}", ("left", "right").index(hand))
                 for camera in range(4) for hand in hands)
    return dict(config, by_hand_camera=[
        dict(hand=("left", "right")[side], camera=camera,
             retained=after[camera, side], removed=before[camera, side] - after[camera, side])
        for camera, side in sorted(views)
    ])


class FrameSelection:
    def __init__(self, config):
        self.config = config
        self.last = {}
        self.exposures = []
        self.poses = {}

    def keep(self, sync, camera, side, label):
        if self.config["mode"] == "stride":
            return sync % self.config["stride"] == 0

        from wilor_label_projection import project_label_points
        uv = project_label_points(label["joints_3d"] + label["trans"], label)
        if uv.shape != (21, 2) or not np.isfinite(uv).all():
            raise ValueError(f"Invalid joint projection at {sync}, {camera}, {side}")
        view = camera, side
        previous = self.last.get(view)
        keep = previous is None or sync != previous[0] + 1
        if not keep:
            keep = np.linalg.norm(uv - previous[1], axis=1).max() >= self.config["threshold_px"]
        self.last[view] = (sync, uv if keep else previous[1])
        return keep

    def record(self, sync, camera, side, frame, label, image):
        self.exposures.append(dict(sync_index=sync, camera=f"camera{camera}", side=side,
                                   source_frame_index=frame, image=image))
        # Use the same first available camera as the full-export anatomy audit.
        self.poses.setdefault((sync, side), (label["joints_3d"], label["mano"]["global_orient"][0]))

    def save(self, root):
        from stages.raw_release import lines
        folder = root / "records"
        lines(folder / "full_exposures.jsonl", self.exposures)
        np.savez(folder / "full_pose_inputs.npz", keys=np.asarray(list(self.poses), dtype=np.int64),
                 joints=np.asarray([v[0] for v in self.poses.values()]),
                 rotations=np.asarray([v[1] for v in self.poses.values()]))


def save_final_poses(root, review, full, cut, unsupported, fit, selected):
    with np.load(root / "records/full_pose_inputs.npz") as data:
        keys, joints, rotations = data["keys"], data["joints"], data["rotations"]
    eligible = Counter((row["sync_index"], row["side"]) for row in full
                       if row["sync_index"] >= cut or (row["sync_index"], row["side"]) not in unsupported)
    keep = []
    for i, (sync, side) in enumerate(keys):
        if (sync, side) not in eligible:
            continue
        keep.append(i)
        if sync < cut and side == 1 and sync in selected:
            j, _ = selected[sync]
            joints[i] += fit["dj"][j] @ (rotations[i] @ fit["ori"][j].T).T
    np.savez(review / "full_pose_evidence.npz", keys=keys[keep], joints=joints[keep],
             exposures=np.asarray([eligible[tuple(key)] for key in keys[keep]]))


def full_evidence(dataset):
    path = dataset / "review/full_pose_evidence.npz"
    if path.is_file():
        return path
    summary = dataset / "summary.json"
    if summary.is_file() and json.loads(summary.read_text()).get("export_frame_selection"):
        raise FileNotFoundError(path)
    return None


def dataset_poses(dataset, side):
    from stages.signed import rows

    evidence = full_evidence(dataset)
    if evidence is not None:
        with np.load(evidence) as data:
            keys = data["keys"]
            mask = keys[:, 1] == side
            return dict(zip(keys[mask, 0], data["joints"][mask])), int(data["exposures"][mask].sum())
    files = {}
    count = 0
    for row in rows(dataset / "index.jsonl"):
        if row["side"] == side:
            files.setdefault(row["sync_index"], row["label"])
            count += 1
    return {t: np.load(dataset / p, allow_pickle=True).item()["joints_3d"] for t, p in files.items()}, count
