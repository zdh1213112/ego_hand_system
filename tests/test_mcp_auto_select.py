import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from test_signed_label_export import paired, public_cli

ROOT = Path(__file__).resolve().parents[1]
PIPE = ROOT / "label_export/pipeline"
sys.path.insert(0, str(PIPE))
from recordings import mcp_auto_select as selection
from recordings.mcp_auto_evidence import Candidate, bootstrap, working_mask


def test_frozen_rule_bytes_and_switch_default():
    assert hashlib.sha256(selection.RULE.read_bytes()).hexdigest() == (
        "6dff48a47f9365ba97933a2573e45f75cb9c2a62b135a6b19c1933c86bbe6c84"
    )
    assert not selection.enabled({})
    assert selection.enabled({}, yaml.safe_load((PIPE / "defaults.yaml").read_text())[selection.OPTION])
    assert selection.enabled({selection.OPTION: True})
    assert selection.enabled({"parameters": {selection.OPTION: True}})
    with pytest.raises(ValueError, match=selection.OPTION):
        selection.enabled({selection.OPTION: False, "parameters": {selection.OPTION: True}})
    with pytest.raises(ValueError, match=selection.OPTION):
        selection.enabled({selection.OPTION: "false"})


@pytest.mark.parametrize("value", [None, False, "top", "nested"])
def test_public_entry_keeps_false_on_original_paths(tmp_path, monkeypatch, value):
    profile = ROOT / "label_export/configs/native_nokov_v4.json"
    config = json.loads(profile.read_text())
    config["sync_mode"] = "imu_gyro"
    for key in ("seed_alignment", "marker_placement", "single_hand_config"):
        config["label_pipeline"][key] = str(profile.parent / config["label_pipeline"][key])
    config.pop(selection.OPTION)
    if value in (False, "top"):
        config[selection.OPTION] = value == "top"
    if value == "nested":
        config["label_pipeline"]["overrides"] = {"parameters": {selection.OPTION: True}}
    source = tmp_path / "profile.json"
    source.write_text(json.dumps(config))
    output = tmp_path / "export"
    called = []

    def pretend(command, **kwargs):
        called.append(command)
        if str(command[2]).endswith("/v4/export.py"):
            dataset = Path(command[-1])
            (dataset / "review").mkdir(parents=True)
            (dataset / "review/quality_alerts.json").write_text(json.dumps(
                dict(alerts=[{"hand": "right", "metric": "anatomy_19"}] if value is False else [],
                     unavailable_metrics=[], manual_review_warning=value is False)))
    with patch("signed_label_export.subprocess.run", side_effect=pretend):
        public_cli(monkeypatch, paired(tmp_path, ["left", "right"]), output, "--optimization-config", source)
    if value in ("top", "nested"):
        assert called[-1][-1] == str(output / "mcp_auto_select/default/optimized")
        assert (output / "optimized/review/mcp_auto_select.json").is_file()
    else:
        assert called[-1][-1] == str(output / "optimized")
        assert not (output / "mcp_auto_select").exists()
        settings = json.loads((output / "settings.json").read_text())
        assert settings["manual_review_warning"] is (value is False)
        if value is False:
            assert settings["quality_alerts"]["alerts"] == [{"hand": "right", "metric": "anatomy_19"}]


def candidate(path, alerted=False):
    dataset = path / "optimized"
    review = dataset / "review"
    review.mkdir(parents=True)
    alerts = [{"hand": "right", "metric": "anatomy_19"}] if alerted else []
    selection.write_json(review / "quality_alerts.json", {"alerts": alerts, "manual_review_warning": alerted})
    return Candidate(path, dataset)


def test_no_alert_zero_extra_runs_and_public_audit(tmp_path):
    base = candidate(tmp_path / "base")
    before = (base.dataset / "review/quality_alerts.json").read_bytes()
    with patch("recordings.mcp_auto_select.rank", side_effect=AssertionError("unexpected ranking")):
        final, proof = selection.coordinate("003", ["left", "right"], base, tmp_path / "ranking",
                                             lambda amounts: pytest.fail(f"unexpected replay {amounts}"), object())
    assert final == base
    assert proof["replay_count"] == 0
    assert proof["final_mm"] == {"left": 1.5, "right": 3.0}
    assert not proof["manual_review_warning"]
    result = selection.install(final, proof, tmp_path)
    assert result.is_symlink()
    assert (result / "review/quality_alerts.json").read_bytes() == before
    assert selection.read(result / "review/mcp_auto_select.json") == proof


def test_frozen_work_mask_excludes_whole_reserved_cameras_and_audit_frames():
    times = np.arange(14)
    dots = np.ones((14, 4, 20, 2))
    work = np.ones((14, 4, 5), bool)
    held = np.zeros_like(work)
    held[:, 2, 0] = True
    work[held] = False
    held[0, 2] = False
    work[0, 2] = True
    marks, _, proof = working_mask(times, 0, dots, work, held, times, {13},
                                   selection.read(selection.RULE)["score"])
    assert not marks[1:, 2].any()
    assert not marks[0, 0].any()
    assert not marks[13].any()
    assert proof["leaked_held_spots"] == 0
    assert proof["cameras"] == 3


def test_bootstrap_uses_matched_pixels_and_sync_blocks():
    policy = selection.read(selection.RULE)["post_selection_holdout"]
    old = {(f, 1, 5, "finger"): (1., 20., 30.) for f in range(13)}
    worse = {key: (1.6, u, v) for key, (_, u, v) in old.items()}
    worse[0, 1, 5, "finger"] = (1.6, 21., 30.)
    proof = bootstrap(old, worse, set(range(13)), policy)
    assert proof["paired_syncs"] == 12
    assert proof["mismatched_rgb_identities"] == 1
    assert proof["stats"]["pooled_p95"]["ci"] == pytest.approx([.6, .6])
    assert not proof["safe"]
    assert bootstrap(old, worse, set(range(12)), policy)["status"] == "insufficient_matched_holdout"


@pytest.mark.parametrize("held_safe", [False, True])
def test_alert_hard_constraint_durable_provisional_and_holdout_fallback(tmp_path, held_safe):
    base = candidate(tmp_path / "base", alerted=True)
    middle = candidate(tmp_path / "middle")
    smallest = candidate(tmp_path / "smallest")
    tiers = {3.0: base, 1.5: middle, 0.0: smallest}
    called = []

    def replay(amounts):
        called.append(amounts)
        return tiers[amounts["right"]]

    def anatomy(arm, side):
        return dict(passed_19=16 if arm is smallest else 18,
                    mean_hyper_pp=0.5, mean_zig_pp=0.9 if arm is smallest else 0.5,
                    surface_pass_ratio=0.9, export_coverage_ratio=0.7)

    def work(recording, side, root, arms, policy):
        assert list(arms) == [3.0, 1.5, 0.0]
        return {3.0: {"score": .5}, 1.5: {"score": .4}, 0.0: {"score": .3}}, {"leaked_held_spots": 0}

    def holdout(recording, side, old, new, policy):
        receipt = selection.read(tmp_path / "ranking/right_provisional.json")
        assert receipt["hands"]["right"]["initial_mm"] == 1.5
        assert receipt["hands"]["right"]["holdout"] == {"status": "pending"}
        assert old == base and new == middle
        return dict(safe=held_safe, status="passed" if held_safe else "regression", paired_syncs=20)

    final, proof = selection.coordinate("191855", ["right"], base, tmp_path / "ranking", replay,
                                         SimpleNamespace(anatomy=anatomy, working=work, holdout=holdout))
    assert called == [{"right": 1.5}, {"right": 0.0}]
    assert final == (middle if held_safe else base)
    assert proof["manual_review_warning"] is not held_safe
    assert proof["final_mm"]["right"] == (1.5 if held_safe else 3.0)
    assert not proof["hands"]["right"]["variants"][0.0]["hard"]["passed_19"]
    assert not proof["hands"]["right"]["variants"][0.0]["hard"]["zig"]
    public = selection.install(final, proof, tmp_path)
    assert selection.read(public / "review/mcp_auto_select.json")["replay_count"] == 2
