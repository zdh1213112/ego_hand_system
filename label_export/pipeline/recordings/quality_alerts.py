"""Advisory per-hand quality checks for an exported v4 recording."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np

PIPE = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text())


def evaluate(hands, thresholds):
    alerts = []
    unavailable = []
    metrics = (
        ("surface_pass_ratio", "min_surface_pass_ratio", float.__lt__),
        ("tip_guard_ratio", "max_tip_guard_ratio", float.__gt__),
        ("held_median_px", "max_held_median_px", float.__gt__),
        ("held_p95_px", "max_held_p95_px", float.__gt__),
    )
    export_floor = thresholds.get("min_export_coverage_ratio")
    for hand, values in hands.items():
        for name, limit, violates in metrics:
            actual = values.get(name)
            if actual is None:
                unavailable.append({"hand": hand, "metric": name})
            elif violates(float(actual), thresholds[limit]):
                alerts.append({"hand": hand, "metric": name, "value": actual,
                               "threshold": thresholds[limit]})
        if values["failed_19"]:
            alerts.append({"hand": hand, "metric": "anatomy_19", "value": values["passed_19"],
                           "threshold": 19, "items": values["failed_19"]})
        coverage = values.get("export_coverage_ratio")
        if export_floor is None:
            continue
        if coverage is None:
            unavailable.append({"hand": hand, "metric": "export_drop"})
        elif coverage < export_floor:
            alerts.append({"hand": hand, "metric": "export_drop", "value": coverage,
                           "threshold": export_floor, "exported_exposures": values["exported_exposures"],
                           "possible_exposures": values["possible_exposures"]})
    return {"manual_review_warning": bool(alerts), "alerts": alerts,
            "unavailable_metrics": unavailable, "thresholds": thresholds, "hands": hands}


def _tip_guard(root, group, hand):
    folder = root / "legacy_stages/mcp_outward_20261119" / group
    for name in ("before_mcp_angle_guard", "final"):
        path = folder / name / f"{hand}_tip_guard.json"
        if path.is_file():
            return read_json(path)["considered"]
    # Older signed exports may have pruned stage caches. Their first report is
    # the tip guard, whereas any subsequent report for the hand is the palm pass.
    log = root / "records/subprocess/runner_mcp.log"
    if log.is_file():
        found = re.search(rf"^{re.escape(group)} {hand} \{{'considered': (\d+), 'remaining':",
                          log.read_text(errors="replace"), re.MULTILINE)
        if found:
            return int(found[1])
    return None


def _held_errors(path, exported_syncs):
    if not path.is_file():
        return []
    result = []
    with path.open() as stream:
        for spot in csv.DictReader(stream):
            if int(spot["sync"]) not in exported_syncs:
                continue
            if spot["subset"] != "wrist_nail" and int(spot["marker"]) % 4 == 3:
                continue
            if spot["candidate_px"]:
                err = float(spot["candidate_px"])
                if np.isfinite(err):
                    result.append(err)
    return result


def collect(root, dataset, thresholds):
    """Use the step-12 independent camera audit and the actual final label poses."""
    from recordings.hands import indexed, from_root
    from stages.legacy.raw_export import setup
    from stages.signed import rows

    case = setup(root / "records/raw_case.json")
    from anatomy_common import REFERENCE, anatomy_stats, signed_flex
    from stages.legacy.solvers.evaluate import gate_anatomy

    reference = read_json(case.assets / "wilor_reference.json")[REFERENCE]
    surface = read_json(root / "review/dataset_targets.json")
    decisions = root / "geometry_input" / case.recording / "decisions"
    labels = {side: {} for side, _ in indexed(from_root(root))}
    exposure_counts = dict.fromkeys(labels, 0)
    for row in rows(dataset / "index.jsonl"):
        side = row["side"]
        labels[side].setdefault(row["sync_index"], row["label"])
        exposure_counts[side] += 1
    measures = {}
    for side, hand in indexed(from_root(root)):
        poses = labels[side]
        joints = [np.load(dataset / path, allow_pickle=True).item()["joints_3d"] for path in poses.values()]
        if joints:
            stats = anatomy_stats(signed_flex(np.asarray(joints, dtype=float), bool(side)))
            failures = [item for item in gate_anatomy(stats, reference[hand])
                        if (item["digit"], item["joint"]) != ("thumb", "CMC")]
        else:
            failures = [{"reason": "no_exported_poses"}]
        valid, passed = surface[hand]["valid"], surface[hand]["passed"]
        guarded = _tip_guard(root, case.recording, hand)
        errors = _held_errors(decisions / f"held_spots_{hand}.csv", poses)
        median, p95 = map(float, np.percentile(errors, [50, 95])) if errors else (None, None)
        possible_exposures = 4 * valid
        measures[hand] = {
            "valid_poses": valid, "surface_passed": passed,
            "surface_pass_ratio": passed / valid if valid else None,
            "tip_guard_considered": guarded, "tip_guard_ratio": guarded / valid if valid and guarded is not None else None,
            "exported_poses": len(poses), "exported_exposures": exposure_counts[side],
            "possible_exposures": possible_exposures,
            "export_coverage_ratio": exposure_counts[side] / possible_exposures if possible_exposures else None,
            "held_spots": len(errors), "held_median_px": median, "held_p95_px": p95,
            "failed_19": failures, "passed_19": 19 - len(failures) if joints else 0,
        }
    report = {"recording": case.recording, "optics_source": "step12_held_all_on_exported_syncs",
              **evaluate(measures, thresholds)}
    from recordings.wrist_stability import GEOMETRY_GUARD, resolve
    if resolve(case.config).get(GEOMETRY_GUARD):
        from recordings.wrist_geometry import reference_events
        events = reference_events(root)
        if events:
            report['wrist_reference_geometry'] = events
    return report


if __name__ == "__main__":
    import yaml

    sys.path[:0] = [str(PIPE), str(PIPE.parent), str(PIPE.parents[1] / "src")]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording_candidate", type=Path)
    parser.add_argument("optimized_dataset", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load((PIPE / "defaults.yaml").read_text())
    print(json.dumps(collect(args.recording_candidate.resolve(), args.optimized_dataset.resolve(),
                             config["quality_alerts"]), indent=2, allow_nan=False))
