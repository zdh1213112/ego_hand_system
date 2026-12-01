"""Replay Steps 08–13 in a private branch of one checked Step 07 recording."""
import copy
from pathlib import Path
import shutil
import subprocess
import sys
import time

PIPE = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(PIPE), str(PIPE.parent), str(PIPE.parents[1] / "src")]

from recordings.mcp_auto_evidence import Candidate
from recordings.mcp_auto_select import HANDS, OPTION, read
from stages.fingerprint import digest
from stages.signed import write_json


def frozen_inputs(source, recording, hands):
    record = read(source / "records/step07/run_record.json")
    if record["state"] != "complete":
        raise ValueError("MCP selection requires a completed Step 07")
    pre = Path("legacy_stages/direction_acceptance_20261119") / recording
    expected = {str(pre / "distal_anatomy" / f"{hand}.npz") for hand in hands}
    if set(record["outputs"]) != expected:
        raise ValueError("Incomplete Step 07 geometry receipt")
    result = dict(record["outputs"])
    for path, sha in result.items():
        if digest(source / path) != sha:
            raise ValueError(f"Step 07 geometry changed: {path}")
    support = [Path("review/wrist_targets.json"),
               Path("native/processed/alignment/synchronization/imu_nokov_sync.json")]
    from recordings.wrist_stability import GEOMETRY_GUARD, resolve
    if resolve(read(source/"records/raw_case.json")).get(GEOMETRY_GUARD):
        path = Path("review/adaptive_wrist/selection.json")
        result[str(path)] = digest(source/path)
    for hand in hands:
        support.append(pre / f"{hand}_observations.npz")
        support.append(Path("legacy_stages") / f"{recording}_soft35_20261119/calibration/{hand}_split.json")
    result.update({str(path): digest(source / path) for path in support if (source / path).is_file()})
    return result


def link(source, dest):
    target = source.resolve(strict=True)
    if dest.is_symlink() and dest.resolve() == target:
        return
    dest.symlink_to(target, target_is_directory=target.is_dir())


def prepare(source, branch, config):
    recording = config["id"]
    root = branch / "fitting/legacy" / recording
    work = root / "legacy_stages"
    for path in (root / "records", root / "review", work):
        path.mkdir(parents=True, exist_ok=True)
    link(source / "native", root / "native")
    from recordings.wrist_stability import GEOMETRY_GUARD, resolve
    if resolve(config).get(GEOMETRY_GUARD):
        decision = Path("review/adaptive_wrist/selection.json")
        (root/decision.parent).mkdir(exist_ok=True)
        link(source/decision, root/decision)
    if (source / "converted").is_dir():
        link(source / "converted", root / "converted")
    for name in ("wrist_targets.json", "wrist_preview", "step04_preview"):
        original = source / "review" / name
        if original.exists():
            link(original, root / "review" / name)
    for name in ("nokov_label_training_20261118", "joint_motion_20261119",
                 "tip_pivot_20261119", f"{recording}_anatomy_20261119", "direction_acceptance_20261119"):
        link(source / "legacy_stages" / name, work / name)
    soft = work / f"{recording}_soft35_20261119"
    soft.mkdir(exist_ok=True)
    original = source / "legacy_stages" / soft.name
    for name in ("baseline", "calibration", "hard", "outward", "soft"):
        link(original / name, soft / name)
    if (original / "optical").is_dir() and not (soft / "optical").exists():
        # Step 09 may overwrite transforms after projecting the new geometry.
        shutil.copytree(original / "optical", soft / "optical")
    return root


def replay(source, branch, settings, amounts, compute, env):
    config = read(source / "records/raw_case.json")
    recording = config["id"]
    local = copy.deepcopy(settings)
    defaults = local["effective_parameters"]["mcp_out_mm"]
    if not amounts.keys() <= defaults.keys() or any(hand not in HANDS for hand in amounts):
        raise ValueError("Missing signed MCP default for a replay hand")
    frozen = frozen_inputs(source, recording, amounts)
    targets = read(source / "review/wrist_targets.json")
    config.update(output_root=str(branch / "fitting"), mcp_out_mode="fixed",
                  wrist_sync={hand: targets[hand]["sync"] for hand in amounts})
    config.pop(OPTION, None)
    config.setdefault("parameters", {}).update(mcp_out_mode="fixed", mcp_out_mm=amounts)
    for hand, mm in amounts.items():
        if defaults[hand] != mm:
            local["signed_parameter_differences"][f"parameters.mcp_out_mm.{hand}"] = {
                "signed": defaults[hand], "effective": mm}
    local["effective_parameters"]["mcp_out_mm"] = {**defaults, **amounts}
    local["effective_parameters"][OPTION] = False
    root = prepare(source, branch, config)
    provenance = dict(source=str(source), frozen_step07=frozen, wrist_sync=config["wrist_sync"], mcp_out_mm=amounts)
    for path, data in ((branch / "provenance.json", provenance),
                       (branch / "recording.json", config),
                       (branch / "settings.json", local)):
        if path.is_file():
            if read(path) != data:
                raise ValueError(f"MCP replay inputs changed: {path}")
        else:
            write_json(path, data)
    dataset = branch / "optimized"
    for step in range(8, 14):
        receipt = branch / f"step{step:02}.json"
        if receipt.is_file() and read(receipt)["exit"] == 0:
            continue
        command = [sys.executable, "-Bu", str(Path(__file__).resolve()), str(root),
                   str(branch / "recording.json"), str(step)]
        if step == 13:
            command = [sys.executable, "-Bu", str(PIPE / "v4/export.py"), "--settings",
                       str(branch / "settings.json"), str(root), str(dataset)]
        started = time.monotonic()
        print(f"[mcp-auto-select] {amounts} step {step:02}", flush=True)
        with (branch / f"step{step:02}.log").open("w") as log:
            result = compute(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        write_json(receipt, dict(command=command, exit=result.returncode, elapsed_s=time.monotonic()-started))
        if result.returncode:
            raise RuntimeError(f"MCP replay failed at Step {step:02}: {log.name}")
    if frozen_inputs(source, recording, amounts) != frozen:
        raise ValueError("Frozen MCP replay evidence changed")
    return Candidate(root, dataset)


def stage(root, config, step):
    from stages.raw_flow import run

    outputs = run(step, config, root)
    if step == 12:
        from recordings.preview import dataset_review

        outputs += dataset_review(root, config)
    write_json(root / "records" / f"mcp_replay_step{step:02}.json",
               {str(path.relative_to(root)): digest(path) for path in outputs})


if __name__ == "__main__":
    stage(Path(sys.argv[1]), read(Path(sys.argv[2])), int(sys.argv[3]))
