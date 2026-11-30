import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from test_signed_label_export import paired, public_cli

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "label_export/pipeline"), str(ROOT / "label_export/joint_refit")]
import bounded_articulation
from bounded_recovery import rank, reasons
from recordings.wrist_stability import resolve


def test_stability_requires_explicit_booleans():
    assert resolve({}) == {}
    assert resolve({"step4_robust_recovery": False}) == {"step4_robust_recovery": False}
    assert resolve({"parameters": {"step4_robust_recovery": True}}) == {"step4_robust_recovery": True}
    with pytest.raises(ValueError, match="step4_robust_recovery"):
        resolve({"step4_robust_recovery": "false"})
    with pytest.raises(ValueError, match="step4_robust_recovery"):
        resolve({"step4_robust_recovery": False, "parameters": {"step4_robust_recovery": True}})


@pytest.mark.parametrize("enabled", [None, False, True])
def test_public_profile_records_explicit_recovery_switch(tmp_path, monkeypatch, enabled):
    profile = ROOT / "label_export/configs/native_nokov_v4.json"
    config = json.loads(profile.read_text())
    config["sync_mode"] = "imu_gyro"
    for key in ("seed_alignment", "marker_placement", "single_hand_config"):
        config["label_pipeline"][key] = str(profile.parent / config["label_pipeline"][key])
    config["mcp_auto_select_on_alert"] = False
    if enabled is None:
        del config["step4_robust_recovery"]
    else:
        config["step4_robust_recovery"] = enabled
    experiment = tmp_path / "wrist.json"
    experiment.write_text(json.dumps(config))
    target = tmp_path / "out"
    with patch("signed_label_export.subprocess.run"):
        public_cli(monkeypatch, paired(tmp_path, ["left", "right"]), target,
                   "--optimization-config", experiment)
    for artifact in ("recording.yaml", "settings.json"):
        settings = yaml.safe_load((target / artifact).read_text())
        if enabled is None:
            assert "step4_robust_recovery" not in settings
        else:
            assert settings["step4_robust_recovery"] is enabled


@pytest.mark.parametrize(
    ("enabled", "initial_right_start", "worse", "retry", "expected"),
    [(False, 49, False, False, "initial"), (False, 50, False, True, "recovery"),
     (True, 49, False, True, "recovery"), (True, 49, True, True, "initial"),
     (True, 0, False, False, "initial")],
)
def test_bounded_recovery_dispatch(tmp_path, monkeypatch, enabled, initial_right_start, worse, retry, expected):
    target = tmp_path / "fit"
    calls = []

    def solve(args):
        calls.append(args.refit_calibration_anchors)
        counts = [30, 48] if worse else [70, 85]
        frames = {
            "left": range(0, counts[0] if calls[-1] else 50),
            "right": range(0, counts[1]) if calls[-1] else range(initial_right_start, 100),
        }
        (args.output / "final").mkdir(parents=True)
        (args.output / "summary.json").write_text(json.dumps({
            "hands": {hand: dict(frames=200, kept=len(times), median_marker_after_mm=1.1)
                      for hand, times in frames.items()}
        }))
        for hand, times in frames.items():
            np.savez(args.output / "final" / f"{hand}_pilot.npz", pair_indices=list(times))

    monkeypatch.setattr(bounded_articulation, "solve", solve)
    argv = ["bounded", "--source", "ref", "--calibrated", "cal", "--skeleton", "sdk",
            "--selection", "selection", "--recover-empty-recording", "--output", str(target)]
    if enabled:
        argv.append("--step4-robust-recovery")
    monkeypatch.setattr(sys, "argv", argv)
    bounded_articulation.main()
    assert calls == ([False, True] if retry else [False])
    assert (target / "initial_pass").is_dir() == (expected == "recovery")
    decision = target / "recovery_decision.json"
    if enabled:
        assert json.loads(decision.read_text())["selected"] == expected
    else:
        assert not decision.exists()


def test_recovery_reasons_use_per_hand_residual_and_support_independently():
    stable = dict(input_frames=300, kept_frames=140, keep_ratio=140/300, marker_median_mm=1.1)
    whole = dict(hands={"right": stable}, shared_frames=140, shared_fraction=1.0)
    assert not reasons(whole)
    bad = {**whole, "hands": {"right": dict(stable, marker_median_mm=2.1)}}
    assert reasons(bad) == ["right:marker_residual"]
    assert rank(whole) > rank(bad)
