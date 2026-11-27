"""Gaussian pose priors in the solver's canonical right-hand local axis angles."""
import json
import pickle

import numpy as np
import torch


def load_prior(kind, hand, assets, models, reference, tensor):
    if kind == "wilor_pose2906":
        names = json.loads((assets / "prior_recordings.json").read_text())
        with np.load(assets / "wilor_pose2906.npz") as z:
            selection = z["selection"]
            side = selection[:, 3] == ("left", "right").index(hand)
            rotvec = z["local_rotvec"]
            samples = tensor(rotvec[side])
            cmc = tensor(rotvec[side & (selection[:, 0] == names.index(reference))])
        mean = samples.mean(0)
    elif kind == "mano_pca":
        with (models / f"MANO_{hand.upper()}.pkl").open("rb") as f:
            model = pickle.load(f, encoding="latin1")
        # Axis angles are axial vectors. Reflection across x negates y and z.
        mirror = np.tile([1, -1, -1], 15) if hand == "left" else np.ones(45)
        mean = tensor(np.asarray(model["hands_mean"]) * mirror)
        scans = np.asarray(model["hands_coeffs"]) @ np.asarray(model["hands_components"])
        samples = tensor(scans * mirror)
        # Same historical thumb reference, independent of the Gaussian fit.
        with np.load(assets / "thumb_cmc_reference_poses.npz") as z:
            if z["recording"].item() != reference:
                raise ValueError("Unexpected anatomical thumb CMC reference")
            cmc = tensor(z[hand])
    else:
        raise ValueError(f"Unknown pose_prior {kind}")
    cov = torch.cov(samples.T)
    regularized = 0.95 * cov + 0.05 * cov.diag().diag() + np.deg2rad(2.0) ** 2 * torch.eye(45, device=cov.device)
    white = torch.linalg.inv(torch.linalg.cholesky(regularized)).T
    return mean, white, cmc, len(samples)
