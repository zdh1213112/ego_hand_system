"""Render on-demand media for the chosen, completed v4 export."""

import argparse
import csv
import subprocess
import fcntl
import json
from pathlib import Path
import sys
import tempfile
import time

PIPE = Path(__file__).resolve().parent / "pipeline"
sys.path.insert(0, str(PIPE))

from stages.fingerprint import digest
from stages.signed import rows, write_json


def read(path):
    return json.loads(path.read_text())


def render_raw(root, config, plan, dest, elapsed):
    import cv2
    import numpy as np
    from recordings import preview
    from recordings.hands import indexed, present
    from stages.raw_release import review

    src = root / "review/dataset_preview"
    native = root / "native/processed/ego/normalized_multiview"
    _, _, clock = preview.source_geometry(native)
    labels = {}
    start = time.monotonic()
    for row in plan["labels"]:
        path = src / row["path"]
        if digest(path) != row["sha256"]:
            raise ValueError(f"Changed review label: {path}")
        labels[row["sync"], row["camera"], row["side"]] = path
    elapsed["step12_input_sha"] = time.monotonic() - start
    dest.mkdir()
    start = time.monotonic()
    board_dir = dest / "anatomy"
    review(root, config["id"], boards_only=board_dir)
    elapsed["step12_anatomy_boards"] = time.monotonic() - start
    start = time.monotonic()
    times = plan["panel_syncs"]
    panels = {}
    for cam in range(4):
        cap = preview.video(native, cam)
        try:
            for sync in sorted({t for values in times.values() for t in values}):
                frame = preview.decode(cap, int(clock[sync][f"camera{cam}_frame_index"]))
                for side, hand in indexed(present(config)):
                    if sync in times[hand]:
                        panels[sync,cam,side] = preview.panel(frame, [labels.get((sync, cam, side))],
                                                             ["final"], f"{hand} cam{cam} {sync}")
        finally:
            cap.release()
    for side, hand in indexed(present(config)):
        for sync in times[hand]:
            path = dest / f"{hand}_sync{sync:04}.jpg"
            if not cv2.imwrite(str(path), np.vstack([panels[sync, cam, side] for cam in range(4)])):
                raise IOError(path)
    elapsed["step12_panels"] = time.monotonic() - start
    start = time.monotonic()
    video = preview.write_video(native, dest, clock, labels, sync_range=config.get("sync_range"))
    elapsed["step12_video"] = time.monotonic() - start
    return video


def render_wrist(root, dest):
    import cv2
    import numpy as np
    from recordings import preview
    from recordings.hands import indexed, present
    from stages.legacy.raw_export import setup
    from stages.legacy.review import wrists

    review = root / "review"
    cfg = read(root / "records/raw_case.json")
    source = review / "wrist_preview"
    proof = read(review / "wrist_preview_targets.json")
    native = root / "native/processed/ego/normalized_multiview"
    _, _, clock = preview.source_geometry(native)
    labels = {}
    for name, expected in proof["media"].items():
        if digest(review/name) != expected:
            raise ValueError(f"Changed wrist review input: {name}")
    with (source/"labels_sha256.csv").open() as stream:
        for row in csv.DictReader(stream):
            path=source/row["relative_path"]
            if digest(path) != row["sha256"]:
                raise ValueError(f"Changed wrist overlay source: {path}")
            labels[int(row["sync"]),int(row["camera"]),int(row["side"])] = path
    dest.mkdir()
    choices=proof["selected"]
    cache = {}
    for c in range(4):
        cap=preview.video(native,c)
        try:
            for sync in sorted({t for lookup in choices.values() for t in lookup.values()}):
                frame=preview.decode(cap,int(clock[sync][f"camera{c}_frame_index"]))
                for side,hand in indexed(present(cfg)):
                    if sync in choices[hand].values():
                        cache[sync,c,side]=preview.panel(frame,[labels.get((sync,c,side))],["MANO"],f"{hand} cam{c} {sync}")
        finally:
            cap.release()
    for side,hand in indexed(present(cfg)):
        for kind,sync in choices[hand].items():
            path=dest/f"{hand}_{kind}.jpg"
            if not cv2.imwrite(str(path),np.vstack([cache[sync,c,side] for c in range(4)])):
                raise IOError(path)
    case=setup(root/"records/raw_case.json")
    targets=read(review/"wrist_targets.json")
    wrists(case, {hand:target["sync"] for hand,target in targets.items()}, boards_only=dest/"legacy")
    return preview.write_video(native,dest,clock,labels,sync_range=cfg.get("sync_range"))


def generate(output):
    from v4.export import main as verify_export, render_video

    output = output.resolve(strict=True)
    with (output / ".export.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dataset = (output / "optimized").resolve(strict=True)
        target = dataset / "review/dataset_targets.json"
        proof = read(target)
        if proof.get("review_media") != "on_demand":
            raise ValueError("This export has no deferred media")
        root = Path(proof["source"]).resolve(strict=True)
        config = read(root / "records/raw_case.json")
        settings = output / "settings.json"
        if read(settings)["effective_parameters"].get("mcp_auto_select_on_alert"):
            selected = read(dataset / "review/mcp_auto_select.json")
            if Path(selected["selected_dataset"]).resolve() != dataset or Path(selected["selected_source"]).resolve() != root:
                raise ValueError("Review media must use the selected MCP candidate")
        start = time.monotonic()
        verify_export(root, dataset, settings=settings)
        elapsed = {"verify_existing_export": time.monotonic() - start}
        proof_digest = digest(target)
        raw_proof = read(root/"review/dataset_targets.json")
        raw_plan = root/"review/dataset_preview/media_inputs.json"
        expected = raw_proof["review_image_sha256"]["dataset_preview/media_inputs.json"]
        if digest(raw_plan) != expected:
            raise ValueError("Changed Step 12 media plan")
        dest = dataset / "review/on_demand"
        if dest.exists():
            receipt = read(dest/"media.json")
            if receipt["target_sha256"] != proof_digest:
                raise ValueError("Media belong to a different selected dataset")
            for name, expected in receipt["files"].items():
                if digest(dest/name) != expected:
                    raise ValueError(f"Changed review media: {name}")
            return dest
        with tempfile.TemporaryDirectory(prefix=".review-media-",dir=dest.parent) as tmp:
            stage = Path(tmp)
            import cv2
            import torch
            # The fitting process produces these boards after its single-thread wrist review.
            cv_threads, torch_threads = cv2.getNumThreads(), torch.get_num_threads()
            try:
                cv2.setNumThreads(1)
                torch.set_num_threads(1)
                raw_video = render_raw(root, config, read(raw_plan), stage/"step12", elapsed)
            finally:
                cv2.setNumThreads(cv_threads)
                torch.set_num_threads(torch_threads)
            primary = output/"fitting/legacy"/config['id']
            wrist_proof = primary/"review/wrist_preview_targets.json"
            if wrist_proof.is_file():
                start = time.monotonic()
                subprocess.run([sys.executable, str(Path(__file__).resolve()), "--wrist", str(primary), str(stage/"step06")], check=True)
                elapsed["step06_media"] = time.monotonic() - start
            final_dir = stage/"v4"
            final_dir.mkdir()
            start = time.monotonic()
            final_video = render_video(root, dataset, final_dir, rows(dataset/"index.jsonl"), config.get("sync_range"))
            elapsed["v4_video"] = time.monotonic() - start
            start = time.monotonic()
            viewer = PIPE/"calibration/marker_placement/build_label_viewer.py"
            subprocess.run([sys.executable,"-B",str(viewer),"--dataset",str(dataset),"--output",str(stage/"viewer"),
                            "--standalone"],check=True)
            report_path = stage/"viewer/build_report.json"
            if report_path.exists():
                report = read(report_path)
                write_json(report_path, dict(report, viewer=str(dest/"viewer/index.html")))
            elapsed["final_viewer"] = time.monotonic() - start
            files = {str(path.relative_to(stage)): digest(path) for path in sorted(stage.rglob("*")) if path.is_file()}
            write_json(stage/"media.json", dict(target_sha256=proof_digest, source_target_sha256=proof["source_target_sha256"],
                                                step12=raw_video, v4=final_video, elapsed_seconds=elapsed, files=files))
            stage.chmod(dest.parent.stat().st_mode & 0o777)
            stage.rename(dest)
        return dest


if __name__ == "__main__":
    if len(sys.argv)==4 and sys.argv[1]=="--wrist":
        import torch, cv2
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        render_wrist(Path(sys.argv[2]),Path(sys.argv[3]))
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="completed recording export directory containing optimized/")
    print(generate(parser.parse_args().output))
