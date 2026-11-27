import hashlib
import json
import pickle
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml

from test_signed_label_export import REPO, paired, public_cli

PIPE = REPO / "label_export/pipeline"
sys.path[:0] = [str(PIPE), str(PIPE / "stages/legacy/solvers")]
from pose_prior import load_prior
from recordings.pose_settings import resolve

ASSETS = PIPE / "assets"
MODELS = REPO / "models/mano"
REF = "pair_20261111_174236"
DEFAULTS = yaml.safe_load((PIPE / "defaults.yaml").read_text())


def tensor(values):
    return torch.as_tensor(values, dtype=torch.float32)


@pytest.mark.parametrize("side,hand", enumerate(("left", "right")))
def test_prior_gaussian_and_anatomical_reference(side, hand, monkeypatch):
    assert DEFAULTS["pose_prior"] == "wilor_pose2906"
    with np.load(ASSETS / "wilor_pose2906.npz") as z:
        mask = z["selection"][:, 3] == side
        poses = tensor(z["local_rotvec"][mask])
        wanted_cmc = tensor(z["local_rotvec"][mask & (z["selection"][:, 0] == 0)])
    raw = torch.cov(poses.T)
    cov = .95 * raw + .05 * raw.diag().diag() + np.deg2rad(2.)**2 * torch.eye(45)
    mean, white, cmc, count = load_prior(DEFAULTS["pose_prior"], hand, ASSETS, MODELS, REF, tensor)
    assert torch.equal(mean, poses.mean(0)) and torch.equal(white, torch.linalg.inv(torch.linalg.cholesky(cov)).T)
    assert torch.equal(cmc, wanted_cmc) and count == len(poses)
    real_load = np.load

    def checked(path, *args, **kwargs):
        assert Path(path).name != "wilor_pose2906.npz"
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", checked)
    first = None
    for _ in range(2):
        m, w, c, n = load_prior("mano_pca", hand, ASSETS, MODELS, REF, tensor)
        if first is not None:
            assert torch.equal(m, first[0]) and torch.equal(w, first[1])
        first = m, w
        assert n == 1554 and torch.equal(c, wanted_cmc)
        assert torch.linalg.matrix_rank(w) == 45 and torch.linalg.eigvalsh(w @ w.T).min() > 0
    with (MODELS / f"MANO_{hand.upper()}.pkl").open("rb") as f:
        native = pickle.load(f, encoding="latin1")
    scans = np.asarray(native["hands_coeffs"]) @ np.asarray(native["hands_components"])
    if hand == "left":
        scans *= np.tile([1, -1, -1], 15)
    covariance = np.cov(scans.T)
    regularized = .95 * covariance + .05 * np.diag(covariance.diagonal()) + np.deg2rad(2.)**2 * np.eye(45)
    np.testing.assert_allclose(w.numpy() @ w.numpy().T, np.linalg.inv(regularized), atol=.002, rtol=.001)
    with (MODELS / "MANO_RIGHT.pkl").open("rb") as f:
        canonical = pickle.load(f, encoding="latin1")
    assert torch.equal(m, tensor(canonical["hands_mean"]))


def test_candidate_profile_changes_only_gaussian():
    for folder in (REPO / "configs", REPO / "label_export/configs"):
        signed = folder / "native_nokov_v4.json"
        assert hashlib.sha256(signed.read_bytes()).hexdigest() == '79094432f3a67ed2459588832cba601035b8be77b29241be03ea2e3b40c1be51'
        base = json.loads((folder / "native_nokov_v4_no_wilor.json").read_text())
        candidate = json.loads((folder / "native_nokov_v4_step1b_mano_pca.json").read_text())
        assert candidate == dict(base, pose_prior="mano_pca")


def test_weights_reach_case_and_subprocess(tmp_path, monkeypatch):
    source = paired(tmp_path, ["left", "right"])
    entry = REPO / "configs/native_nokov_v4_step1b_mano_pca.json"
    profile = json.loads(entry.read_text())
    for key in ("seed_alignment", "marker_placement", "single_hand_config"):
        profile["label_pipeline"][key] = str(entry.parent / profile["label_pipeline"][key])
    weights = {"left": .03, "right": .03}
    profile["prior_weight"] = weights
    cfg = tmp_path / "profile.json"
    cfg.write_text(json.dumps(profile))
    out = tmp_path / "out"
    with patch("signed_label_export.subprocess.run") as launch:
        public_cli(monkeypatch, source, out, "--optimization-config", cfg)
    effective = json.loads((out / "settings.json").read_text())
    parameters = yaml.safe_load((out / "recording.yaml").read_text())["parameters"]
    for key, expected in (("prior_weight", weights), ("pose_prior", "mano_pca")):
        assert effective[key] == effective["effective_parameters"][key] == parameters[key] == expected
    env = launch.call_args_list[-1].kwargs["env"]
    assert json.loads(env["EGO_PRIOR_WEIGHT"]) == weights and env["EGO_POSE_PRIOR"] == "mano_pca"
    assert resolve({"parameters": {"prior_weight": {"right": .03}}}, DEFAULTS)["prior_weight"] == weights
    with pytest.raises(ValueError, match="Conflicting"):
        resolve({"prior_weight": weights, "parameters": {"prior_weight": DEFAULTS["prior_weight"]}}, DEFAULTS)


@pytest.mark.parametrize("value", [{"middle": 0}, {"left": -.1, "right": .3}, {"left": True, "right": .03}])
def test_invalid_weights(value):
    with pytest.raises(ValueError, match="prior_weight"):
        resolve({"prior_weight": value}, DEFAULTS)
