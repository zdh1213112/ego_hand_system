"""Physical evidence for the frozen MCP rule, with held cameras read separately."""
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from recordings.mcp_curve import work_cameras
from stages.signed import rows


@dataclass(frozen=True)
class Candidate:
    root: Path
    dataset: Path


def exported_poses(candidate, side):
    poses = {}
    for row in rows(candidate.dataset / "index.jsonl"):
        if row["side"] == side:
            poses.setdefault(row["sync_index"], candidate.dataset / row["label"])
    return poses


def cohort_syncs(candidate, side):
    from recordings.export_selection import full_evidence
    evidence = full_evidence(candidate.dataset)
    if evidence is None:
        return set(exported_poses(candidate, side))
    with np.load(evidence) as data:
        keys = data["keys"]
        return set(keys[keys[:, 1] == side, 0])


def anatomy(candidate, side):
    from stages.legacy.raw_export import setup

    case = setup(candidate.root / "records/raw_case.json")
    from anatomy_common import REFERENCE, anatomy_stats, flags, signed_flex
    from recordings.quality_alerts import read_json
    from stages.legacy.solvers.evaluate import gate_anatomy

    hand = ("left", "right")[side]
    from recordings.export_selection import dataset_poses
    poses, coverage = dataset_poses(candidate.dataset, side)
    surface = read_json(candidate.root / "review/dataset_targets.json")[hand]
    valid = surface["valid"]
    ratios = dict(surface_pass_ratio=surface["passed"] / valid if valid else None,
                  export_coverage_ratio=coverage / (4 * valid) if valid else None,
                  exported_syncs=len(poses), exported_exposures=coverage)
    if not poses:
        return dict(ratios, passed_19=0, mean_hyper_pp=None, mean_zig_pp=None)
    reference = read_json(case.assets / "wilor_reference.json")[REFERENCE][hand]
    joints = list(poses.values())
    flex = signed_flex(np.asarray(joints, dtype=float), bool(side))
    hyper, zig = flags(flex)
    failures = [item for item in gate_anatomy(anatomy_stats(flex), reference)
                if (item["digit"], item["joint"]) != ("thumb", "CMC")]
    return dict(ratios, passed_19=19-len(failures), failed_19=failures,
                mean_hyper_pp=float(100*hyper.mean()), mean_zig_pp=float(100*zig.mean()))


def working_mask(times, side, dots, work, held, frozen, excluded, policy):
    if dots.shape != (len(times), 4, 20, 2) or np.any(work & held):
        raise ValueError("Invalid frozen working and held camera evidence")
    allowed = work_cameras(times, side, work, held)
    marks = work.repeat(4, axis=-1) & allowed[:, :, None] & np.isfinite(dots).all(-1)
    marks[~np.isin(times, frozen) | np.isin(times, tuple(excluded))] = False
    active = marks.any(-1).sum(0) >= policy["camera_min_frames"]
    marks[:, ~active] = False
    if (marks & held.repeat(4, axis=-1)).any():
        raise ValueError("Held camera evidence entered the MCP work cohort")
    keep = marks.any((1, 2))
    proof = dict(syncs=int(keep.sum()), cameras=int(active.sum()),
                 views_by_camera=marks.any(-1).sum(0).tolist(), spots=int(marks.sum()),
                 excluded_held_syncs=len(excluded), leaked_held_spots=0)
    return marks, keep, proof


def working(recording, side, base, candidates, policy):
    from recordings.preview import source_geometry
    from recordings.quality_alerts import read_json
    from stages.geometry import project

    hand = ("left", "right")[side]
    stages = base / "legacy_stages"
    source = stages / "direction_acceptance_20261119" / recording
    observations = source / f"{hand}_observations.npz"
    calibration = stages / f"{recording}_soft35_20261119/calibration/{hand}_split.json"
    if not observations.is_file() or not calibration.is_file():
        return {}, dict(unavailable="frozen_working_observations_or_split_missing", leaked_held_spots=0)
    split = read_json(calibration)
    excluded = set(split["held_sync"]) | set(split["optical_sync"])
    with np.load(source / "distal_anatomy" / f"{hand}.npz") as file:
        frozen = file["pair_indices"]
    with np.load(observations) as file:
        times = file["times"]
        dots, work, held = (file[k] for k in ("dots", "work_mask", "held_mask"))
        np.testing.assert_array_equal(file["camera_ids"], np.arange(4))
    marks, keep, proof = working_mask(times, side, dots, work, held, frozen, excluded, policy)
    if proof["cameras"] < policy["min_cameras"] or proof["syncs"] < policy["min_sync_frames"]:
        return {}, dict(proof, unavailable="insufficient_working_evidence")
    stamps, marks, dots = times[keep], marks[keep], dots[keep]
    cameras, transforms, _ = source_geometry(base / "native/processed/ego/normalized_multiview")
    np.testing.assert_array_equal(policy["marker_ids"], np.arange(4, 24))
    scores, unrankable = {}, {}
    reference = validity = None
    for amount, candidate in candidates.items():
        path = candidate.root / "geometry_input" / recording / "tracks" / f"{hand}.npz"
        with np.load(path) as file:
            indices = np.searchsorted(file["pair_indices"], stamps)
            if (indices >= len(file["pair_indices"])).any() or not np.array_equal(file["pair_indices"][indices], stamps):
                unrankable[str(amount)] = "candidate_missing_frozen_syncs"
                continue
            predict = file["predicted24"][indices].astype(float)
            target = file["target24"][indices, 3:].astype(float)
            valid = file["marker_valid"][indices, 3:].astype(bool)
        if reference is None:
            reference, validity = target, valid
        elif not np.array_equal(valid, validity) or not np.allclose(
                target[valid], reference[valid], atol=1e-8, rtol=0):
            unrankable[str(amount)] = "candidate_changed_frozen_nokov_identity"
            continue
        uv = np.stack([project(predict[:, 4:], rt, cam, side) for rt, cam in zip(transforms, cameras)], axis=1)
        errors = np.linalg.norm(uv-dots, axis=-1)
        local = np.linalg.norm(predict[:, 3:]-target, axis=-1)*1000
        if not np.isfinite(errors[marks]).all() or not np.isfinite(local[valid]).all() or not valid.any(1).all():
            unrankable[str(amount)] = "candidate_invalid_marker_evidence"
            continue
        work_px = float(np.median([np.median(err[mask]) for err, mask in zip(errors, marks)]))
        nokov_mm = float(np.median(np.nanmedian(np.where(valid, local, np.nan), axis=1)))
        a, b = policy["weights"]
        scores[amount] = dict(work_px=work_px, nokov_mm=nokov_mm,
                              score=a*work_px/policy["work_px_scale"] + b*nokov_mm/policy["nokov_mm_scale"])
    return scores, dict(proof, unrankable=unrankable)


def held_points(root, recording, hand):
    by_key = {}
    path = root / "geometry_input" / recording / "decisions" / f"held_spots_{hand}.csv"
    if not path.is_file():
        return by_key
    with path.open() as stream:
        for row in csv.DictReader(stream):
            sync, cam, marker = map(int, (row["sync"], row["camera"], row["marker"]))
            subset = row["subset"]
            if not row["candidate_px"] or (subset != "wrist_nail" and marker % 4 == 3):
                continue
            value = float(row["candidate_px"])
            if np.isfinite(value):
                key = (sync, cam, marker, subset)
                if key in by_key:
                    raise ValueError(f"Repeated held bright spot {key} in {path}")
                by_key[key] = (value, float(row["u"]), float(row["v"]))
    return by_key


def bootstrap(a, b, common, policy):
    both = [key for key in sorted(a.keys() & b.keys()) if key[0] in common]
    paired = [key for key in both if np.allclose(a[key][1:], b[key][1:], atol=1e-6, rtol=0)]
    grouped = defaultdict(list)
    for key in paired:
        grouped[key[0]].append((a[key][0], b[key][0]))
    result = dict(paired_syncs=len(grouped), paired_spots=len(paired),
                  mismatched_rgb_identities=len(both)-len(paired))
    if len(grouped) < policy["minimum_paired_syncs"]:
        return dict(result, status="insufficient_matched_holdout", safe=False)
    groups = [np.asarray(group) for group in grouped.values()]
    med = np.array([np.median(group, axis=0) for group in groups])
    p95 = np.array([np.percentile(group, 95, axis=0) for group in groups])

    def changes(ix):
        pooled = np.concatenate([groups[i] for i in ix])
        return [np.median(pooled[:, 1]-pooled[:, 0]), np.median(med[ix, 1]-med[ix, 0]),
                np.diff(np.median(pooled, axis=0))[0], np.diff(np.percentile(pooled, 95, axis=0))[0],
                np.diff(np.median(med[ix], axis=0))[0], np.diff(np.median(p95[ix], axis=0))[0]]

    n = len(groups)
    conf = policy["bootstrap"]
    point = changes(np.arange(n))
    rng = np.random.default_rng(conf["seed"])
    boot = [changes(rng.integers(n, size=n)) for _ in range(conf["replicates"])]
    intervals = np.percentile(boot, conf["ci"], axis=0).T
    names = ("paired_spot_median", "paired_frame_median", "pooled_median",
             "pooled_p95", "equal_frame_median", "equal_frame_p95")
    stats = {}
    for key, delta, ci in zip(names, point, intervals):
        limit = policy["max_p95_degradation_px" if key.endswith("p95") else "max_median_degradation_px"]
        stats[key] = dict(delta_px=float(delta), ci=ci.tolist(), limit_px=limit, regression=bool(ci[0] > limit))
    safe = not any(item["regression"] for item in stats.values())
    return dict(result, safe=safe, status="passed" if safe else "regression", stats=stats)


def holdout(recording, side, old, new, policy):
    hand = ("left", "right")[side]
    common = cohort_syncs(old, side) & cohort_syncs(new, side)
    return bootstrap(held_points(old.root, recording, hand), held_points(new.root, recording, hand), common, policy)


def pre_export_holdout(recording, side, old, new, policy):
    hand = ("left", "right")[side]
    split = Path("legacy_stages") / f"{recording}_soft35_20261119/calibration/{hand}_split.json"
    from recordings.quality_alerts import read_json

    try:
        reserved = set(read_json(old.root / split)["optical_sync"])
        challenger_reserved = set(read_json(new.root / split)["optical_sync"])
    except FileNotFoundError:
        return dict(status="missing_reserved_optical_syncs", safe=False)
    if reserved != challenger_reserved:
        raise ValueError("MCP candidates must share the same reserved optical syncs")
    result = bootstrap(held_points(old.root, recording, hand),
                       held_points(new.root, recording, hand), reserved, policy)
    return dict(result, cohort="pre_export_optical_syncs")
