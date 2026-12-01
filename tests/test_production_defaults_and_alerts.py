"""Cover the public cutover, legacy rollback, and non-blocking quality checks."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from test_signed_label_export import LEGACY_PROFILE, REPO, paired, public_cli

@pytest.mark.parametrize("hands", [["left", "right"], ["right"]])
def test_public_cutover_profile(tmp_path, monkeypatch, hands):
    source = paired(tmp_path, hands)
    out = tmp_path / "out"
    alert = {"manual_review_warning": False, "unavailable_metrics": [], "alerts": []}

    def finish_export(command, **kwargs):
        name = Path(command[2]).name
        if name == "export_glove_labels.py":
            sync_dir = out / "fitting/legacy" / source.name / "native/processed/alignment/synchronization"
            sync_dir.mkdir(parents=True, exist_ok=True)
            (sync_dir / "sync_selection.json").write_text('{"effective_sync_mode":"imu_gyro"}')
        elif name == "export.py":
            review = Path(command[-1]) / "review"
            review.mkdir(parents=True, exist_ok=True)
            (review / "quality_alerts.json").write_text(json.dumps(alert))

    with patch("signed_label_export.subprocess.run", side_effect=finish_export) as launch:
        public_cli(monkeypatch, source, out)
        public_cli(monkeypatch, source, out, "--resume")
    settings = json.loads((out / "settings.json").read_text())
    recording = yaml.safe_load((out / "recording.yaml").read_text())
    assert settings["present_hands"] == hands
    assert settings["wrist_reference_geometry_guard"] is recording["wrist_reference_geometry_guard"] is True
    assert settings["single_hand_pipeline"] == "unified_v4"
    assert settings["sync_mode"] == recording["sync_mode"] == "auto_fallback"
    assert settings["effective_sync_mode"] == "imu_gyro"
    assert settings["wilor_gate"] == "sdk_and_optics"
    assert settings["gate_holdout_policy"] == "per_frame_cycle"
    assert settings["optical_holdout_camera"] is None
    assert all(settings[k] for k in ("fast_exact_pipeline", "batched_window_fit", "deterministic_contour"))
    assert settings["batched_fit"] == {
        "odd_even_windows": False, "early_stopping": False, "compiled_step": False,
        "fast_alignment_solver": False, "skip_unused_seed_exports": True,
    }
    assert settings["pose_prior"] == "wilor_pose2906"
    assert settings["prior_weight"] == {"left": 0.03, "right": 0.3}
    assert settings["mcp_out_mode"] == "fixed"
    assert settings["effective_parameters"]["mcp_out_mm"] == {"left": 1.5, "right": 3.0}
    assert settings["effective_parameters"]["legacy_recording_overrides"]["group_009"]["mcp_out_mm"]["right"] == 1.8
    assert recording["native_wilor"] is None
    assert all(not weight["used"] and weight["sha256"] is None for weight in settings["observation_weights"].values())
    assert [Path(c.args[0][2]).name for c in launch.call_args_list] == [
        "export_glove_labels.py", "export.py", "export_glove_labels.py", "export.py",
    ]
    assert recording["step4_robust_recovery"] is True
    for option in ("step4_robust_recovery", "mcp_auto_select_on_alert"):
        assert settings["effective_parameters"][option] is True
        assert f"parameters.{option}" not in settings["signed_parameter_differences"]
    assert settings["mcp_auto_select"]["replay_count"] == 0
    assert not settings["manual_review_warning"] and settings["quality_alerts"]["alerts"] == []


def test_legacy_profile_restores_signed_switches(tmp_path, monkeypatch):
    profile = json.loads(LEGACY_PROFILE.read_text())
    original = {k: profile[k] for k in ("schema_version", "label_pipeline")}
    payload = (json.dumps(original, indent=2) + "\n").encode()
    assert hashlib.sha256(payload).hexdigest() == "79094432f3a67ed2459588832cba601035b8be77b29241be03ea2e3b40c1be51"
    observations = tmp_path / "old_observations.npz"
    observations.touch()
    out = tmp_path / "out"
    with patch("signed_label_export.subprocess.run"):
        public_cli(monkeypatch, paired(tmp_path, ["left", "right"]), out,
                   "--optimization-config", LEGACY_PROFILE, "--wilor-observations", observations)
    settings = json.loads((out / "settings.json").read_text())
    recording = yaml.safe_load((out / "recording.yaml").read_text())
    assert recording["native_wilor"] == str(observations)
    for option in ("step4_robust_recovery", "mcp_auto_select_on_alert"):
        assert settings["effective_parameters"][option] is False
    assert not (out / "mcp_auto_select").exists()
    for field in ("wilor_gate", "sync_mode", "single_hand_pipeline", "deterministic_contour"):
        assert settings[field] == recording[field] == profile[field]
    for field in ("fast_exact_pipeline", "batched_window_fit"):
        assert settings[field] is False
    assert not any(settings["batched_fit"].values())


def test_quality_alerts_are_per_hand():
    from recordings.quality_alerts import evaluate

    thresholds = yaml.safe_load((REPO / "label_export/pipeline/defaults.yaml").read_text())["quality_alerts"]
    normal = dict(surface_pass_ratio=.98, tip_guard_ratio=.02, held_median_px=4.2,
                  held_p95_px=9.5, passed_19=19, failed_19=[],
                  exported_exposures=4303, possible_exposures=5444, export_coverage_ratio=4303/5444)
    assert not evaluate({"left": normal}, thresholds)["manual_review_warning"]
    failed = dict(digit="ring", joint="zig", measured=4.96, limit=2.104)
    abnormal = dict(normal, surface_pass_ratio=.93, tip_guard_ratio=.092,
                    held_p95_px=12.13, passed_19=18, failed_19=[failed])
    result = evaluate({"left": normal, "right": abnormal}, thresholds)
    assert result["manual_review_warning"]
    assert {(a["hand"], a["metric"]) for a in result["alerts"]} == {
        ("right", k) for k in ("anatomy_19", "surface_pass_ratio", "tip_guard_ratio", "held_p95_px")
    }
    assert result["alerts"][-1]["items"] == [failed]
    missing = evaluate({"left": dict(normal, held_median_px=None, held_p95_px=None)}, thresholds)
    assert not missing["manual_review_warning"]
    assert len(missing["unavailable_metrics"]) == 2
    drop = dict(normal, exported_exposures=931, possible_exposures=1844, export_coverage_ratio=931/1844)
    result = evaluate({"left": normal, "right": drop}, thresholds)
    assert result["manual_review_warning"]
    assert result["alerts"] == [{
        "hand": "right", "metric": "export_drop", "value": 931/1844,
        "threshold": thresholds["min_export_coverage_ratio"],
        "exported_exposures": 931, "possible_exposures": 1844,
    }]
