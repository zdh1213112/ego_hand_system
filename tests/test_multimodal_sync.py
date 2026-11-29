"""Physical clock evidence, including a moving camera and sub-frame exposure times."""

import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "label_export"))
sys.path.insert(0, str(ROOT / "label_export/pipeline"))
from label_export_settings import resolve_sync_mode
from stages import multimodal_sync as sync
from stages import sync_optical as optical
from stages import synchronize


def test_default_clock_and_configuration(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["sync", "--ego-mcap", "in", "--nokov-csv", "rigid", "--output-dir", "out"],
    )
    assert synchronize.parse_args().sync_mode == resolve_sync_mode({}) == "imu_gyro"
    assert (
        resolve_sync_mode({"parameters": {"sync_mode": "imu_accel_optical"}})
        == "imu_accel_optical"
    )
    assert resolve_sync_mode({"sync_mode": "auto_fallback"}) == "auto_fallback"
    with pytest.raises(ValueError, match="sync_mode"):
        resolve_sync_mode(
            {"sync_mode": "imu_gyro", "parameters": {"sync_mode": "imu_accel_optical"}}
        )


@pytest.mark.parametrize("gyro", ["strong", "usable", "weak", "failed"])
def test_auto_fallback_keeps_gyro_bytes_or_runs_multimodal(tmp_path, monkeypatch, gyro):
    import argparse

    gyro_body = json.dumps({"status": "ok", "confidence": gyro, "time_mapping": {"b_s": 3.9570822139136466}})
    optical_body = json.dumps({"status": "ok", "confidence": "strong", "time_mapping": {"b_s": 1.283307}})
    calls = []

    def fake(args, *, announce=True):
        calls.append(args.sync_mode)
        if args.sync_mode == "imu_gyro" and gyro == "failed":
            return 2
        text = gyro_body if args.sync_mode == "imu_gyro" else optical_body
        (args.output_dir / "imu_nokov_sync.json").write_text(text)
        (args.output_dir / "imu_nokov_aligned_signals.csv").write_text(args.sync_mode)
        return 0

    monkeypatch.setattr(synchronize, "synchronize", fake)
    args = argparse.Namespace(sync_mode="auto_fallback", output_dir=tmp_path)
    assert synchronize.synchronize_auto(args) == 0
    expected = ["imu_gyro"] if gyro == "strong" else ["imu_gyro", "imu_accel_optical"]
    assert calls == expected
    decision = json.loads((tmp_path / synchronize.SYNC_SELECTION).read_text())
    assert decision["gyro_confidence"] == gyro
    assert decision["sync_mode"] == "auto_fallback"
    assert decision["effective_sync_mode"] == expected[-1]
    assert (tmp_path / "imu_nokov_sync.json").read_text() == (gyro_body if gyro == "strong" else optical_body)
    assert (tmp_path / "imu_nokov_aligned_signals.csv").read_text() == expected[-1]


def test_signed_recording_sync_lock_reaches_public_pipeline(tmp_path, monkeypatch):
    import yaml
    from unittest.mock import patch
    from label_export_settings import recording_sync_mode
    from test_signed_label_export import paired, public_cli

    source = tmp_path / "pair_20261111_191855"
    paired(tmp_path, ["right"]).rename(source)
    profile = ROOT / "label_export/configs/native_nokov_v4_unified_single.json"
    config = json.loads(profile.read_text())
    config["sync_mode"] = "auto_fallback"
    for key in ("seed_alignment", "marker_placement", "single_hand_config"):
        config["label_pipeline"][key] = str(profile.parent / config["label_pipeline"][key])
    experiment = tmp_path / "cutover.json"
    experiment.write_text(json.dumps(config))
    out = tmp_path / "out"
    with patch("signed_label_export.subprocess.run"):
        public_cli(monkeypatch, source, out, "--optimization-config", experiment)
        public_cli(monkeypatch, source, out, "--optimization-config", experiment, "--resume")
    recording = yaml.safe_load((out / "recording.yaml").read_text())
    settings = json.loads((out / "settings.json").read_text())
    assert recording["sync_mode"] == recording["parameters"]["sync_mode"] == "imu_accel_optical"
    assert settings["requested_sync_mode"] == "auto_fallback"
    assert settings["effective_sync_mode"] == "imu_accel_optical"
    assert recording_sync_mode("imu_gyro", {"sync_mode": "imu_accel_optical"}) == "imu_gyro"
    assert recording_sync_mode("auto_fallback", {}) == "auto_fallback"


def test_flat_and_periodic_optical_evidence_cannot_rescue():
    b = 1.1
    grid = b + np.arange(-0.25, 0.251, 0.002)
    for line in [np.ones(len(grid)), np.sin((grid - b) * np.pi / 0.1) ** 2]:
        scores = np.broadcast_to(line, (60, 4, len(grid)))
        r = sync.decide(
            grid, scores, np.arange(60.0), b, 0.95, {"b_s": b, "correlation": 0.99}
        )
        assert r["confidence"] == "weak"


def test_physical_four_camera_subframe_shift_with_rotating_head(tmp_path):
    # The world-space hand follows a rapidly rotating head plus independent finger motion.
    b = 0.017
    duration = 30.0
    t = np.arange(0, duration + 0.5, 0.01)
    rig = Rotation.from_euler("y", 0.65 * np.sin(1.7 * t))
    head = np.column_stack(
        (0.10 * np.sin(0.9 * t), 0.055 * np.cos(1.3 * t), 0.04 * np.sin(2.1 * t))
    )
    marker = np.random.default_rng(408).uniform(
        [-0.090, -0.057, 0.48], [0.085, 0.052, 0.55], size=(24, 3)
    )

    def hand(t):
        return (
            marker[None]
            + np.stack(
                (
                    0.061 * np.sin(2.9 * t) + 0.026 * np.cos(4.1 * t),
                    0.050 * np.cos(2.5 * t),
                    0.012 * np.sin(4 * t),
                ),
                axis=1,
            )[:, None]
        )

    body = hand(t)
    world = np.einsum("tij,tkj->tki", rig.as_matrix(), body) + head[:, None]
    stamp = np.rint(1000 * t).astype(int)
    xyz = ["x_mm", "y_mm", "z_mm"]
    quat = ["qx", "qy", "qz", "qw"]
    pose = pd.DataFrame(head * 1000, columns=xyz)
    pose[quat] = rig.as_quat()
    pose["valid_numeric"] = 1
    pose["rigid_body_name"] = "head"
    pose["device_timestamp_raw"] = stamp
    pose.to_csv(tmp_path / "nokov_rigid_bodies.csv", index=False)
    obs = pd.DataFrame(world.reshape(-1, 3) * 1000, columns=xyz)
    obs["valid"] = 1
    obs["marker_index"] = np.tile(np.arange(24), len(t))
    obs["markerset_name"] = "right_hand_test"
    obs["device_timestamp_raw"] = np.repeat(stamp, 24)
    obs.to_csv(tmp_path / "nokov_markers.csv", index=False)
    (tmp_path / "asset_descriptions.json").write_text(
        json.dumps({"marker_sets": {"right_hand_test": list(range(24))}})
    )
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"T_cam0_head": np.eye(4).tolist()}))
    (tmp_path / "calibration").mkdir()
    exposures = np.arange(int(duration * 30)) / 30
    rows = {}
    for c in range(4):
        T = np.eye(4)
        T[0, 3] = c * 0.012
        K = np.array([[430.0, 0.0, 160.0], [0.0, 430.0, 120.0], [0.0, 0.0, 1.0]])
        cam = (np.linalg.inv(T), K, np.zeros(4))
        (tmp_path / f"calibration/camera{c}.json").write_text(
            json.dumps(
                dict(T_base_camera=T.tolist(), K=K.tolist(), distortion=[0.0] * 4)
            )
        )
        folder = tmp_path / f"cameras/camera{c}"
        folder.mkdir(parents=True)
        writer = cv2.VideoWriter(
            str(folder / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240)
        )
        assert writer.isOpened()
        for projected in optical.project(hand(exposures + b), np.eye(4), cam):
            im = np.full((240, 320, 3), 30, np.uint8)
            for x, y in np.rint(projected).astype(int):
                cv2.circle(im, (x, y), 3, (240, 240, 240), -1, cv2.LINE_AA)
            writer.write(im)
        writer.release()
        rows[f"camera{c}_frame_index"] = np.arange(len(exposures))
        rows[f"camera{c}_timestamp_ns"] = np.rint(exposures * 1e9).astype(np.int64)
    pd.DataFrame(rows).to_csv(tmp_path / "multiview_frames.csv", index=False)
    mapping = dict(
        ego_origin_timestamp_ns=0,
        nokov_origin_timestamp_raw=0,
        nokov_seconds_per_timestamp_unit=0.001,
        nokov_origin_field="device_timestamp_raw",
        rigid_body="head",
    )
    audit = sync.measure(
        tmp_path,
        tmp_path,
        seed,
        mapping,
        0.028,
        0.61,
        {"b_s": 0.02, "correlation": 0.95},
        tmp_path,
    )
    assert audit["confidence"] == "strong"
    assert abs(audit["b_s"] - b) < 0.006
    assert audit["a"] == 1.0


def test_accelerometer_candidate_responds_to_physical_shift():
    t = np.arange(0.0, 30.0, 0.01)
    b = 0.27

    def signal(t):
        x = t - 10.0
        return np.exp(-0.013 * x * x) * np.sin(4.8 * t + 0.06 * t * t) + 0.24 * np.sin(
            8.7 * t
        )

    xyz = np.column_stack((signal(t - b), np.zeros((len(t), 2))))
    acc = np.column_stack(
        (
            np.gradient(np.gradient(signal(t), 0.01), 0.01),
            np.zeros(len(t)),
            np.full(len(t), 9.81),
        )
    )
    peak = sync.acceleration_peak(t, acc, t, np.zeros_like(acc), t, xyz, 1.0, 8.0, 0.26)
    assert abs(peak["b_s"] - b) < 0.015 and peak["correlation"] > 0.95


@pytest.mark.parametrize("mode", ["imu_accel_optical", "auto_fallback"])
def test_signed_entry_records_effective_sync_mode(tmp_path, monkeypatch, mode):
    import yaml
    from unittest.mock import patch
    from test_signed_label_export import paired, public_cli

    pair = paired(tmp_path, ["left", "right"])
    profile = ROOT / "label_export/configs/native_nokov_v4_no_wilor.json"
    config = json.loads(profile.read_text())
    config["sync_mode"] = mode
    for key in ("seed_alignment", "marker_placement", "single_hand_config"):
        config["label_pipeline"][key] = str(
            profile.parent / config["label_pipeline"][key]
        )
    experiment = tmp_path / "config.json"
    experiment.write_text(json.dumps(config))
    out = tmp_path / "export"
    def finish_stage(command, **kwargs):
        if mode == "auto_fallback" and Path(command[2]).name == "export_glove_labels.py":
            sync_dir = out / "fitting/legacy" / pair.name / "native/processed/alignment/synchronization"
            sync_dir.mkdir(parents=True)
            (sync_dir / synchronize.SYNC_SELECTION).write_text(json.dumps({
                "sync_mode": mode, "effective_sync_mode": "imu_gyro",
            }))

    with patch("signed_label_export.subprocess.run", side_effect=finish_stage):
        public_cli(monkeypatch, pair, out, "--optimization-config", experiment)
    cfg = yaml.safe_load((out / "recording.yaml").read_text())
    settings = json.loads((out / "settings.json").read_text())
    assert (
        cfg["sync_mode"]
        == cfg["parameters"]["sync_mode"]
        == settings["effective_parameters"]["sync_mode"]
        == mode
    )
    if mode == "auto_fallback":
        assert settings["effective_sync_mode"] == "imu_gyro"


def test_sparse_optical_read_uses_exact_decoded_ordinals(monkeypatch):
    from v4 import optics

    observed = []

    class Decoder:
        index = 0

        def grab(self):
            self.index += 1
            return True

        def read(self):
            im = np.full((16, 16, 3), self.index, np.uint8)
            self.index += 1
            return True, im

        def release(self):
            pass

    def peaks(gray, guide, config):
        observed.append(int(gray[0, 0]))
        return np.empty((0, 2))

    monkeypatch.setattr(optical.cv2, "VideoCapture", lambda *a: Decoder())
    monkeypatch.setattr(optics, "peaks", peaks)
    camera = np.eye(4), np.eye(3), np.zeros(4)
    pts = np.zeros((151, 48, 3))
    pts[:, :, 2] = 1.0
    times = np.arange(151) * 0.01
    indices = np.array([[5, 47, 95, 141]]).T
    optical.read_spots(
        Path("."),
        [camera],
        np.eye(4),
        range(4),
        indices * 0.01,
        indices,
        times,
        pts,
        0.0,
    )
    assert observed == [5, 5, 47, 47, 95, 95, 141, 141]
