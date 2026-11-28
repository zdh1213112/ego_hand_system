import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PIPE = ROOT / "label_export/pipeline"
sys.path.insert(0, str(PIPE))
from recordings import mcp_settings
from recordings.mcp_curve import decide, physical_score, work_cameras, refine_grid

GRID = np.arange(-1.5, 4.51, 0.25)


def sample(centers):
    profiles = np.square(GRID[None, :] - np.array(centers)[:, None])
    return np.tile(profiles[None], (56, 1, 1))


def test_fixed_defaults_and_blind_fallback():
    defaults = yaml.safe_load((PIPE / "defaults.yaml").read_text())
    for group, right in [("group_003", 3.0), ("group_009", 1.8)]:
        cfg = dict(id=group)
        assert mcp_settings.mode(cfg) == "fixed"
        assert mcp_settings.amounts(cfg, defaults) == dict(left=1.5, right=right)
        cfg["mcp_out_mode"] = "auto_1dof"
        assert mcp_settings.amounts(cfg, defaults) == dict(left=1.5, right=3.0)
        cfg["parameters"] = dict(mcp_out_mm=dict(left=0.0))
        assert mcp_settings.amounts(cfg, defaults)["left"] == 0.0
    with pytest.raises(ValueError):
        mcp_settings.mode(
            dict(mcp_out_mode="auto_1dof", parameters=dict(mcp_out_mode="fixed"))
        )


def test_recover_single_minimum():
    result = decide(sample([1.75] * 4), 3.0, GRID)
    assert result["status"] == "adopted" and result["effective_mm"] == 1.75
    assert all(r["ci95"][0] > 0.1 for r in result["shoulders"].values())


@pytest.mark.parametrize(
    "cost,reason",
    [
        (np.zeros((56, 4, len(GRID))), "flat_or_competing_minimum"),
        (sample([1, 1, 3, 3]), "camera_minima_disagree"),
        (sample([1.75] * 4)[:3], "insufficient_frames_or_cameras"),
        (sample([5.0] * 4), "boundary_minimum"),
        (np.minimum(sample([1.0] * 4), sample([3.5] * 4)), "flat_or_competing_minimum"),
    ],
)
def test_uncertain_curves_reproducibly_fall_back(cost, reason):
    result = decide(cost, 3.0, GRID)
    assert result == decide(cost, 3.0, GRID)
    assert result["effective_mm"] == 3.0 and result["manual_review_warning"]
    assert result["status"] == "fallback_to_default" and reason in result["reasons"]


@pytest.mark.parametrize("policy,value", [("auto_1dof", 1.25), ("coarse_3tier", 1.5)])
def test_public_entry_persists_selection_and_restores_measured_settings(
    tmp_path, monkeypatch, policy, value
):
    from test_signed_label_export import paired, public_cli

    pair = paired(tmp_path, ["left", "right"])
    source = ROOT / "label_export/configs/native_nokov_v4_no_wilor.json"
    profile = json.loads(source.read_text())
    profile["mcp_out_mode"] = policy
    for k in ("seed_alignment", "marker_placement", "single_hand_config"):
        profile["label_pipeline"][k] = str(source.parent / profile["label_pipeline"][k])
    experiment = tmp_path / "profile.json"
    experiment.write_text(json.dumps(profile))
    out = tmp_path / "out"

    def fake_run(cmd, **kw):
        if not any("export_glove_labels.py" in str(a) for a in cmd):
            return
        cfg = yaml.safe_load((out / "recording.yaml").read_text())
        assert cfg["mcp_out_mode"] == policy
        review = out / "fitting/legacy" / cfg["id"] / "review"
        review.mkdir(parents=True, exist_ok=True)
        for h, val in (("left", value), ("right", 3.0)):
            result = dict(
                hand=h,
                effective_mm=val,
                status="adopted" if h == "left" else "fallback_to_default",
                manual_review_warning=h == "right",
                reasons=[] if h == "left" else ["camera_minima_disagree"],
            )
            (review / f"mcp_{policy}_{h}.json").write_text(json.dumps(result))

    with patch("signed_label_export.subprocess.run", side_effect=fake_run):
        for extra in ([], ["--resume"]):
            public_cli(
                monkeypatch, pair, out, "--optimization-config", experiment, *extra
            )
            params = json.loads((out / "settings.json").read_text())[
                "effective_parameters"
            ]
            assert params["mcp_out_mode"] == policy and params["mcp_out_mm"] == dict(
                left=value, right=3.0
            )
            assert params["mcp_out_decisions"]["right"]["manual_review_warning"]


def test_signed_export_and_training_profiles_keep_their_recorded_sha256():
    import hashlib

    signed_v4 = "79094432f3a67ed2459588832cba601035b8be77b29241be03ea2e3b40c1be51"
    fingerprints = {
        "configs/native_nokov_v4.json": signed_v4,
        "label_export/configs/native_nokov_v4.json": signed_v4,
        "training/configs/glove/nokov_v4_joint_lora.yaml": "42d796c6b2a784ab26e5038ec5ee946926d0513bc36bcf596292731457ad0d80",
        "training/configs/glove/nokov_v4_bbox_pinhole.yaml": "f49184eaf536c10e3f22db19eb0ae04564ba865440a6f8da34649ded168b68cf",
    }
    for name, expected in fingerprints.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected


@pytest.mark.parametrize(
    "value,expected,warning",
    [
        (0.0, 0.0, False),
        (-0.25, 0.0, False),
        (-0.5, 0.0, False),
        (-0.75, 0.0, True),
        (-1.0, 0.0, True),
        (0.75, 0.75, False),
    ],
)
def test_signed_internal_minimum(value, expected, warning):
    v = decide(sample([value] * 4), 3.0, GRID)
    assert v["status"] == "adopted" and v["minimum_mm"] == value
    assert v["effective_mm"] == expected and v["manual_review_warning"] is warning


@pytest.mark.parametrize("edge", [-1.5, 4.5])
def test_both_extreme_boundaries_require_review(edge):
    v = decide(sample([edge] * 4), 1.5, GRID)
    assert (
        v["status"] == "fallback_to_default"
        and v["effective_mm"] == 1.5
        and v["manual_review_warning"]
    )
    assert np.all((refine_grid(edge) >= -1.5) & (refine_grid(edge) <= 4.5))


def test_held_camera_and_side_diagnostics_cannot_score():
    from inspect import signature

    assert list(signature(physical_score).parameters) == [
        "contour_px",
        "spots_px",
        "nokov_mm",
        "work",
    ]
    work = np.ones((1, 4, 5), bool)
    held = np.zeros_like(work)
    held[0, 2, 4] = True
    allowed = work_cameras([7], 1, work, held)
    assert allowed.tolist() == [[True, True, False, True]]
    px = np.ones((1, 4))
    s1 = physical_score(px, 2 * px, np.array([3.0]), allowed)
    px[0, 2] = 1.0e10
    np.testing.assert_equal(s1, physical_score(px, 2 * px, np.array([3.0]), allowed))
    assert s1[0, 0] == 2 and np.isnan(s1[0, 2])


def test_actual_negative_calibration_and_frozen_mounts(tmp_path, monkeypatch):
    # Legacy modules bind recording paths on import. Isolate the real-model test from other cases.
    import os
    import subprocess

    c = tmp_path / "case.json"
    c.write_text(
        json.dumps(
            dict(
                id="test",
                recording_output=str(tmp_path),
                marker_placement=str(ROOT / "configs/glove_marker_placement.json"),
            )
        )
    )
    env = dict(
        os.environ,
        LABEL_PIPELINE_CASE=str(c),
        PYTHONPATH=os.pathsep.join(
            map(
                str,
                [
                    PIPE / "stages/legacy/solvers",
                    PIPE,
                    ROOT / "label_export",
                    ROOT / "scripts",
                    ROOT / "src",
                ],
            )
        ),
    )
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "model-check"],
        check=True,
        env=env,
    )


def real_model_check():
    import torch
    from mcp_measure import fit_context, refit_pose, MOUNTS, fingerprint
    from fit_outward import palm_calibration, prepare
    from anatomy_common import make_model

    model = make_model("cpu")
    z = dict(
        faces=np.asarray(model.faces),
        attachment_faces=np.arange(21) * 7,
        barycentric=np.full((21, 3), 1 / 3, np.float32),
        attachment_local_offsets_m=np.zeros((21, 3), np.float32),
        betas=np.zeros(10, np.float32),
        cuff_pivot_camera0_canonical_m=np.zeros((1, 3), np.float32),
        anatomy_lower_degrees=np.full(45, -75),
        anatomy_upper_degrees=np.full(45, 75),
        hand_pose_pca=np.zeros((1, 45), np.float32),
        global_orient=np.zeros((1, 3)),
        joints=np.zeros((1, 21, 3)),
    )
    f = fit_context(z)
    original = fingerprint([z[k] for k in MOUNTS])
    snap = []
    for value in [0.0, -1.5, -0.75, -0.75]:
        beta, rot, record = palm_calibration(f, z["betas"], value)
        if value < 0:
            achieved = np.array(record["achieved_outward_mm"])
            assert (achieved < 0).all() and abs(achieved - value).max() < 0.30
        v = f.model.v_template.numpy() + np.einsum(
            "vck,k->vc", f.model.shapedirs.numpy(), beta
        )
        for root in (f.model.J_regressor.numpy() @ v)[[1, 4, 10, 7]]:
            a, b, c = (v[z["faces"]] - root).astype(float).transpose(1, 0, 2)
            na, nb, nc = [np.linalg.norm(k, axis=1) for k in (a, b, c)]
            dot = lambda x, y: (x * y).sum(1)
            winding = np.arctan2(
                dot(a, np.cross(b, c)),
                na * nb * nc + dot(a, b) * nc + dot(b, c) * na + dot(c, a) * nb,
            ).sum() / (2 * np.pi)
            assert abs(winding) > 0.9
        seed = prepare(f, z, beta, rot)
        if value == 0:
            target = f.kin.evaluate(seed)[1].numpy() / 1000
            z["target24_uncorrected"] = np.pad(target, ((0, 0), (3, 0), (0, 0)))
            z["marker_valid"] = np.ones((1, 24), bool)
        q = refit_pose(f, z, seed)
        assert fingerprint([z[k] for k in MOUNTS]) == original
        np.testing.assert_array_equal(f.kin.bar.numpy(), z["barycentric"])
        np.testing.assert_array_equal(
            f.kin.offset.numpy(), z["attachment_local_offsets_m"] * 1000
        )
        snap.append(q.numpy().copy())
    np.testing.assert_array_equal(snap[-2], snap[-1])

    # Real stage-08 numerical kernels. Every tier sees original mounts on entry,
    # recalibrates them, then fits the fingers again with that tier's fitted mounts.
    import mcp_coarse
    import fit_outward

    n = 6
    z["joints"] = np.repeat(f.kin.evaluate(seed)[0].numpy() / 1000, n, axis=0)
    for key in (
        "global_orient",
        "hand_pose_pca",
        "cuff_pivot_camera0_canonical_m",
        "marker_valid",
    ):
        z[key] = np.repeat(z[key], n, axis=0)
    z.update(
        pair_indices=np.arange(n),
        isolated_pose=np.zeros(n, bool),
        marker_names=np.arange(24),
        tip_cap_per_pose_mm=np.full(n, 3.0),
        marker_error_mm=np.ones((n, 24)),
    )
    z["predicted24"] = np.repeat(z["target24_uncorrected"], n, axis=0)
    z["target24"] = z["predicted24"].copy()
    z["target24"][:, 3:, 1] += 0.001
    f.group, f.hand, f.ts = "test", "right", z["pair_indices"]
    f.targets = f.tensor(z["target24"][:, 3:]) * 1000
    f.valid = f.tensor(z["marker_valid"][:, 3:])
    f.tip = f.tensor(z["joints"][:, [4, 8, 12, 16, 20]]) * 1000
    f.range_min = f.tensor(np.full((5, 3), -70))
    old_fingers, old_patches = fit_outward.fit_fingers, fit_outward.fit_surface_patches

    def actual_fingers(*args):
        finger_mounts.append(args[0].kin.offset.clone())
        return old_fingers(*args)

    with (
        patch.object(
            fit_outward,
            "make_split",
            return_value=(np.ones(n, bool), np.zeros(n, bool)),
        ),
        patch.object(
            fit_outward, "fit_surface_patches", wraps=old_patches
        ) as recalibrate,
        patch.object(fit_outward, "fit_fingers", side_effect=actual_fingers),
    ):
        for tier in (0.0, 1.5, 3.0):
            finger_mounts = []
            _, _, audit = mcp_coarse.fit_tier(f, z, tier)
            assert audit["initial_mount_sha256"] == original
            assert audit["calibrated_mount_sha256"] != original
            assert len(finger_mounts) == 2 and not torch.equal(*finger_mounts)
            assert torch.count_nonzero(finger_mounts[0]) == 0
        assert recalibrate.call_count == 3


if __name__ == "__main__" and sys.argv[1:] == ["model-check"]:
    real_model_check()


def test_coarse_009_is_blind_to_recorded_exception():
    defaults = yaml.safe_load((PIPE / "defaults.yaml").read_text())
    assert mcp_settings.amounts(
        dict(id="group_009", mcp_out_mode="coarse_3tier"), defaults
    ) == dict(left=1.5, right=3.0)


def test_coarse_decision_uses_only_matched_work_physics():
    from inspect import signature
    from recordings.mcp_tiers import select

    assert list(signature(select).parameters) == [
        "spots_px",
        "nokov_mm",
        "work",
        "default",
    ]
    work = np.ones((64, 4), bool)
    work[np.arange(64), np.arange(64) % 4] = False
    spots = np.ones((3, 64, 4, 2))
    marks = np.ones((3, 64, 4))
    spots[1] *= 0.8
    marks[1] *= 0.9
    decision = select(spots, marks, work, 3.0)
    assert (decision["status"], decision["effective_mm"]) == ("adopted", 1.5)
    spots[:, ~work, :] = 1e8
    assert select(spots, marks, work, 3.0) == decision
    spots[:] = 1.0
    marks[:] = 1.0
    flat = select(spots, marks, work, 3.0)
    assert (flat["status"], flat["effective_mm"]) == ("fallback_to_default", 3.0)
    marks[1, 1, 1] = np.nan
    assert select(spots, marks, work, 3.0)["reasons"] == [
        "unmatched_physical_observations"
    ]


def test_coarse_weighted_percentiles_match_explicit_block_draws():
    from recordings.mcp_tiers import _resample_statistics

    values = np.arange(30, dtype=float).reshape(6, 5)
    values[::2, 0] = np.nan
    counts = np.array([[2, 2, 0, 0, 1, 1], [0, 0, 2, 2, 1, 1]])
    draws = [np.repeat(values, c, axis=0) for c in counts]
    for p in ((0.5, 0.95), (0.5,)):
        expected = [
            sum(np.nanquantile(x, p)) + (np.nanmean(x) if len(p) == 1 else 0)
            for x in draws
        ]
        np.testing.assert_allclose(_resample_statistics(values, counts, p), expected)
