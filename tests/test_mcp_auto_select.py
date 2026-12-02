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
from recordings.mcp_auto_evidence import Candidate, bootstrap, pre_export_holdout, working_mask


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


@pytest.mark.parametrize("use_main_profile", [False, True])
def test_zero_first_profile_reaches_the_public_fit(tmp_path, monkeypatch, use_main_profile):
    profile = ROOT / "label_export/configs/native_nokov_v4_0mm_first.json"
    if use_main_profile:
        config = json.loads((profile.parent / "native_nokov_v4.json").read_text())
        assert config[selection.POLICY_OPTION] == selection.LEGACY
        config[selection.POLICY_OPTION] = selection.ZERO_FIRST
        for key in ("contour_mask_archive", "dense_mask_inputs"):
            assert config["fast_exact"][key] is False
            config["fast_exact"][key] = True
        for key in ("parallel_hand_camera_fit", "compact_fit_candidates", "review_media_on_demand"):
            assert config[key] is False
            config[key] = True
        for key in ("single_hand_config", "marker_placement", "seed_alignment"):
            config["label_pipeline"][key] = str(profile.parent / config["label_pipeline"][key])
        profile = tmp_path / "native_nokov_v4.json"
        profile.write_text(json.dumps(config))
    output = tmp_path / "export"

    def pretend(command, **kwargs):
        if str(command[2]).endswith("/export_glove_labels.py"):
            sync = output / "fitting/legacy/recording/native/processed/alignment/synchronization"
            sync.mkdir(parents=True)
            selection.write_json(sync / "sync_selection.json", {"effective_sync_mode": "imu_gyro"})
        if str(command[2]).endswith("/v4/export.py"):
            dataset = Path(command[-1])
            (dataset / "review").mkdir(parents=True)
            selection.write_json(dataset / "review/quality_alerts.json", dict(
                alerts=[], unavailable_metrics=[], manual_review_warning=False))

    with patch("signed_label_export.subprocess.run", side_effect=pretend):
        public_cli(monkeypatch, paired(tmp_path, ["left", "right"]), output,
                   "--optimization-config", profile)
    expected = {"left": 0.0, "right": 0.0}
    if use_main_profile:
        settings = selection.read(output / "settings.json")
        assert "_comments" not in settings["optimization_config_content"]
        assert all(settings["fast_exact"][key] for key in ("contour_mask_archive", "dense_mask_inputs"))
        assert all(settings[key] for key in ("parallel_hand_camera_fit", "compact_fit_candidates", "review_media_on_demand"))
    assert selection.read(output / "recording.json")["parameters"]["mcp_out_mm"] == expected
    proof = selection.read(output / "optimized/review/mcp_auto_select.json")
    assert proof["policy"] == selection.ZERO_FIRST
    assert proof["final_mm"] == expected
    assert proof["replay_count"] == 0


@pytest.mark.parametrize(("coverage", "delta", "safe", "selected"), [
    (0.60, -1.0, True, 0.0), (0.75, 0.0, True, 0.0),
    (0.75, -1.0, False, 0.0), (0.75, -1.0, True, 1.5),
])
@pytest.mark.parametrize("hand", ["left", "right"])
def test_zero_first_only_replays_one_challenger(tmp_path, coverage, delta, safe, selected, hand):
    base = candidate(tmp_path / "base", alerted=True)
    middle = candidate(tmp_path / "middle")
    quality = base.dataset / "review/quality_alerts.json"
    selection.write_json(quality, dict(selection.read(quality),
        alerts=[{"hand": hand, "metric": "anatomy_19"}], thresholds=dict(min_export_coverage_ratio=0.63)))
    replays = []

    def replay(amounts):
        replays.append(amounts)
        return middle

    def anatomy(arm, side):
        return dict(passed_19=19, mean_hyper_pp=0.5, mean_zig_pp=0.5, exported_syncs=30,
                    export_coverage_ratio=coverage if arm is middle else 0.59)

    def holdout(recording, side, first, second, policy):
        assert (first, second) == (base, middle)
        return dict(safe=safe, stats={key: dict(ci=[delta, delta], limit_px=limit)
                                     for key, limit in (("pooled_median", 0.2), ("pooled_p95", 0.5))})

    final, proof = selection.coordinate("recording", [hand], base, tmp_path / "ranking", replay,
                                         SimpleNamespace(anatomy=anatomy, pre_export_holdout=holdout),
                                         mode=selection.ZERO_FIRST)
    assert replays == [{hand: 1.5}]
    assert proof["final_mm"] == {hand: selected}
    assert final == (middle if selected else base)
    assert proof["manual_review_warning"] is (selected == 0.0)


@pytest.mark.parametrize("right_improves", [False, True])
def test_two_alerted_hands_share_a_replay_and_verify_a_mixed_winner(tmp_path, right_improves):
    base = candidate(tmp_path / "base", alerted=True)
    both = candidate(tmp_path / "both")
    only_left = candidate(tmp_path / "only_left", alerted=True)
    quality = base.dataset / "review/quality_alerts.json"
    selection.write_json(quality, dict(selection.read(quality),
        alerts=[{"hand": hand, "metric": "anatomy_19"} for hand in ("left", "right")],
        thresholds=dict(min_export_coverage_ratio=0.63)))
    replays = []
    comparisons = []

    def replay(amounts):
        replays.append(amounts)
        return both if amounts["right"] else only_left

    def anatomy(arm, side):
        return dict(passed_19=19, mean_hyper_pp=0.5, mean_zig_pp=0.5, exported_syncs=30,
                    export_coverage_ratio=0.75)

    def holdout(recording, side, first, second, policy):
        comparisons.append((side, second))
        delta = -1.0 if side == 0 or right_improves else 0.0
        return dict(safe=True, stats={key: dict(ci=[delta, delta], limit_px=limit)
                                     for key, limit in (("pooled_median", 0.2), ("pooled_p95", 0.5))})

    final, proof = selection.coordinate("recording", ["left", "right"], base, tmp_path / "ranking", replay,
                                         SimpleNamespace(anatomy=anatomy, pre_export_holdout=holdout),
                                         mode=selection.ZERO_FIRST)
    assert replays[0] == {"left": 1.5, "right": 1.5}
    assert comparisons[:2] == [(0, both), (1, both)]
    if right_improves:
        assert len(replays) == 1
        assert final == both
    else:
        assert replays[1:] == [{"left": 1.5, "right": 0.0}]
        assert comparisons[2:] == [(0, only_left)]
        assert final == only_left
    assert proof["final_mm"] == {"left": 1.5, "right": 1.5 if right_improves else 0.0}


def test_pre_export_holdout_uses_reserved_points_without_exported_labels(tmp_path):
    def artifact(name, error):
        root = tmp_path / name
        split = root / "legacy_stages/recording_soft35_20261119/calibration/right_split.json"
        split.parent.mkdir(parents=True)
        selection.write_json(split, dict(optical_sync=list(range(14))))
        path = root / "geometry_input/recording/decisions/held_spots_right.csv"
        path.parent.mkdir(parents=True)
        path.write_text("sync,camera,marker,subset,candidate_px,u,v\n" + "".join(
            f"{frame},1,5,finger,{error},23,45\n" for frame in range(15)))
        return Candidate(root, root / "optimized")

    policy = selection.read(selection.RULE)["post_selection_holdout"]
    result = pre_export_holdout("recording", 1, artifact("first", 2.0), artifact("second", 1.0), policy)
    assert result["cohort"] == "pre_export_optical_syncs"
    assert result["paired_syncs"] == result["paired_spots"] == 14
    assert result["stats"]["pooled_p95"]["ci"] == [-1.0, -1.0]
