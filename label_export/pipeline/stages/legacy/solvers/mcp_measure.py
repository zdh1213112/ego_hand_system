"""Blind one-dimensional MCP calibration on ordinary poses and working-camera exposures."""

import hashlib
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

import case_settings as case
from anatomy_common import (
    compose,
    finger_prior,
    flags,
    gate_and_errors,
    make_model,
    run_model,
    signed_flex,
)
from fit_outward import ROOTS, apply_mounts, base_path, palm_calibration, prepare
from observations import geometry, project
from optical_holdout import assign

PIPE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PIPE))
from recordings.mcp_curve import (
    COARSE,
    decide,
    physical_score,
    refine_grid,
    save_curves,
    work_cameras,
)
from v4.optics import peaks

STATIC = (
    "betas",
    "faces",
    "attachment_faces",
    "barycentric",
    "attachment_local_offsets_m",
    "anatomy_lower_degrees",
    "anatomy_upper_degrees",
)
PER_POSE = (
    "global_orient",
    "hand_pose_pca",
    "joints",
    "cuff_pivot_camera0_canonical_m",
    "target24_uncorrected",
    "marker_valid",
    "pair_indices",
    "predicted24",
    "tip_reference_m",
    "tip_cap_per_pose_mm",
)
TIPS = np.array([4, 8, 12, 16, 20])
MOUNTS = ("attachment_faces", "barycentric", "attachment_local_offsets_m")


def fingerprint(arrays):
    digest = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        digest.update(str((a.dtype.str, a.shape)).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def camera_policy(group, hand, times):
    side = int(hand == "right")
    allowed = work_cameras(times, side)
    path = base_path(group, hand).parent.parent / (hand + "_observations.npz")
    if path.is_file():
        with np.load(path) as obs:
            if {"work_mask", "held_mask", "camera_ids"} <= set(obs.files):
                if list(obs["camera_ids"]) != list(range(4)):
                    raise ValueError(
                        "Unexpected camera order in physical holdout masks"
                    )
                common, i, j = np.intersect1d(times, obs["times"], return_indices=True)
                allowed[i] = work_cameras(
                    common, side, obs["work_mask"][j], obs["held_mask"][j]
                )
    return allowed


def photo_features(im, uv, other, joints):
    from image_constraints import segment

    good = np.isfinite(uv).all(1)
    points = uv[good]
    lo = np.maximum(0, np.floor(points.min(0) - 55).astype(int))
    hi = np.minimum(im.shape[1::-1], np.ceil(points.max(0) + 55).astype(int))
    if (hi - lo < 30).any():
        return None
    crop = im[lo[1] : hi[1], lo[0] : hi[0]]
    guide = uv - lo
    axis = joints[ROOTS].mean(0) - joints[0]
    obs, _ = segment(
        crop, guide[good], other[np.isfinite(other).all(1)] - lo, joints[0] - lo, axis
    )
    if obs is None:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    boundary = np.asarray(obs["points"])
    mask = obs["mask"]
    # Blur and severe occlusion checks do not demand spread or straight fingers.
    if cv2.Laplacian(gray, cv2.CV_32F)[mask.astype(bool)].var() < 40:
        return None
    xy = np.rint(guide[good]).astype(int)
    distance = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
    xy = np.clip(xy, 0, np.array(mask.shape[::-1]) - 1)
    if (distance[xy[:, 1], xy[:, 0]] <= 10).mean() < 0.8:
        return None
    hits = assign(guide, peaks(gray, [guide], case.params["v4"]["optics"]), 6, 1.0, 5)
    if len(hits) < 2:
        return None
    ids = np.array(sorted(hits), int)
    return dict(
        points=boundary + lo,
        ids=ids,
        spots=np.stack([hits[k] + lo for k in ids]),
        origin=lo,
        size=hi - lo,
    )


def collect(group, hand, *, exclude_isolated=False):
    sys.path.insert(0, str(PIPE / "calibration/personal_hand_calibration"))
    path, cameras, rt, rows = geometry(group)
    split_path = (
        case.stage(group + "_soft35_20261119") / "calibration" / (hand + "_split.json")
    )
    split = json.loads(split_path.read_text())
    train = (
        set(split["fit_sync"]) - set(split["held_sync"]) - set(split["optical_sync"])
    )
    side = int(hand == "right")
    with np.load(base_path(group, hand)) as src:
        times = src["pair_indices"]
        ordinary = ~src["isolated_pose"].astype(bool) if exclude_isolated else np.ones(len(times), bool)
        z = {k: src[k] for k in (*STATIC, *PER_POSE)}
    targets = z["target24_uncorrected"]
    z["marker_valid"] = z["marker_valid"].astype(bool) & np.isfinite(targets).all(2)
    allowed = camera_policy(group, hand, times)
    with np.load(base_path(group, "left" if side else "right")) as opposite:
        other = dict(zip(opposite["pair_indices"], opposite["target24_uncorrected"]))
    last = int(len(rows) * case.params["train_ratio"])
    allowed &= np.stack(
        [
            (
                (project(z["joints"], rt[c], cam, side) >= 6)
                & (
                    project(z["joints"], rt[c], cam, side)
                    < np.array(cam.image_size) - 6
                )
            ).all((1, 2))
            for c, cam in enumerate(cameras)
        ],
        1,
    )
    eligible = np.flatnonzero(
        np.isin(times, sorted(train))
        & ordinary
        & (times < last)
        & (z["marker_valid"].sum(1) >= 19)
        & (allowed.sum(1) >= 2)
    )
    strata = [[] for _ in range(64)]
    # Visit chronologically with a small reserve per time bin when an adjacent bin is occluded.
    with ExitStack() as stack:
        streams = [
            cv2.VideoCapture(
                str(path / f"cameras/camera{c}/video.mp4"),
                cv2.CAP_FFMPEG,
                [cv2.CAP_PROP_N_THREADS, 1],
            )
            for c in range(4)
        ]
        for cap in streams:
            stack.callback(cap.release)
        next_id = [0] * 4
        for i in eligible:
            t = int(times[i])
            bin_id = min(
                63,
                int(
                    64
                    * (t - times[eligible[0]])
                    / (times[eligible[-1]] - times[eligible[0]] + 1)
                ),
            )
            if len(strata[bin_id]) >= 3:
                continue
            views = {}
            for c in np.flatnonzero(allowed[i]):
                c = int(c)
                idx = int(rows[t][f"camera{c}_frame_index"])
                cap = streams[c]
                if idx < next_id[c]:
                    raise ValueError("Native exposure order changed")
                while next_id[c] < idx:
                    if not cap.grab():
                        raise IOError(f"Missing camera{c} exposure {next_id[c]}")
                    next_id[c] += 1
                ok, im = cap.read()
                next_id[c] += 1
                if not ok:
                    raise IOError(f"Missing camera{c} exposure {idx}")
                uv = project(targets[i], rt[c], cameras[c], side)
                uv[~z["marker_valid"][i]] = np.nan
                opposing = (
                    project(other[t], rt[c], cameras[c], 1 - side)
                    if t in other
                    else np.empty((0, 2))
                )
                row = photo_features(
                    im, uv, opposing, project(z["joints"][i], rt[c], cameras[c], side)
                )
                if row is not None:
                    row["ordinal"] = idx
                    views[c] = row
            if len(views) >= 2:
                strata[bin_id].append((i, views))
    choices = sorted(
        [s[j] for j in range(3) for s in strata if len(s) > j][:64], key=lambda x: x[0]
    )
    ids = np.array([i for i, _ in choices], int)
    for key in PER_POSE:
        z[key] = z[key][ids]
    work = np.array(
        [[c in views for c in range(4)] for _, views in choices], bool
    ).reshape(-1, 4)
    assert not (work & ~allowed[ids]).any()
    return SimpleNamespace(
        z=z,
        views=[v for _, v in choices],
        cameras=cameras,
        rt=rt,
        side=side,
        work=work,
        group=group,
        hand=hand,
        eligible=len(eligible),
    )


def fit_context(z):
    device = torch.device("cpu")

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    fit = SimpleNamespace(
        model=make_model(device),
        dev=device,
        tensor=tensor,
        lo=tensor(z["anatomy_lower_degrees"]).flatten(),
        hi=tensor(z["anatomy_upper_degrees"]).flatten(),
    )
    fit.axes = finger_prior.rest_axes(
        fit.model, tensor(z["betas"]), device, include_thumb=True
    )
    apply_mounts(fit, z)
    return fit


@torch.no_grad()
def refit_pose(fit, z, seed):
    """Damped marker-only Gauss–Newton. Cuff and global rotation stay fixed; translation follows the palm."""
    target = fit.tensor(np.nan_to_num(z["target24_uncorrected"][:, 3:])) * 1000
    valid = fit.tensor(z["marker_valid"][:, 3:])[:, :, None]
    q = seed.clone()
    # 45 finger angles (degrees), 3 translation coordinates (mm); no shape or mount DOFs.
    slots = torch.tensor([*range(45), 48, 49, 50], device=fit.dev)
    identity = torch.eye(len(slots), device=fit.dev)
    perturb = torch.eye(51, device=fit.dev)[slots] * 0.075
    for start in range(0, len(q), 16):
        batch = q[start : start + 16]
        origin = batch.clone()
        n = len(batch)
        measured = target[start : start + n]
        mask = valid[start : start + n]

        def residual(p):
            mounts = fit.kin.evaluate(p.reshape(-1, 51))[1].reshape(n, -1, 21, 3)
            # Pseudo-Huber weights limit isolated surface-marker noise.
            error = (mounts - measured[:, None]) * mask[:, None]
            return (error / torch.sqrt(1 + torch.sqrt(1 + (error / 3.0) ** 2))).flatten(
                2
            )

        for _ in range(7):
            variants = torch.cat((batch[:, None], batch[:, None] + perturb), dim=1)
            r = residual(variants)
            jac = (r[:, 1:] - r[:, :1]) / 0.075
            step = torch.linalg.solve(
                jac @ jac.transpose(1, 2) + 0.09 * identity, -jac @ r[:, 0, :, None]
            ).squeeze(2)
            moves = torch.zeros_like(batch)
            moves[:, slots] = step.clamp(-4, 4)
            trials = (
                batch[:, None]
                + moves[:, None] * batch.new_tensor([0.0, 0.5, 1.0])[None, :, None]
            )
            trials[:, :, :45] = trials[:, :, :45].clamp(fit.lo[:45], fit.hi[:45])
            trials[:, :, 48:] = trials[:, :, 48:].clamp(
                origin[:, None, 48:] - 12, origin[:, None, 48:] + 12
            )
            loss = residual(trials).square().sum(2)
            batch.copy_(trials[torch.arange(n), loss.argmin(1)])
    return q


def contour_error(projected, faces, feature):
    # Union the actual projected MANO faces. Supersampling keeps subpixel shifts observable.
    lo = feature["origin"]
    w, h = feature["size"]
    scale = 2
    mask = np.zeros((h * scale, w * scale), np.uint8)
    triangles = np.rint((projected - lo) * scale).astype(np.int32)[faces]
    for triangle in triangles:
        cv2.fillConvexPoly(mask, triangle, 1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("Candidate mesh has no visible outline")
    outline = np.vstack(contours).reshape(-1, 2) / scale + lo
    return cKDTree(outline).query(feature["points"])[0].mean()


@torch.no_grad()
def evaluate(obs, fit, z, amount):
    beta, rot, _ = palm_calibration(fit, z["betas"], float(amount))
    seed = prepare(fit, z, beta, rot)
    q = refit_pose(fit, z, seed)
    joints, surface, *_ = fit.kin.evaluate(q)
    pose = compose(q[:, :45].reshape(-1, 5, 3, 3), fit.model, fit.axes)
    mesh, _, _ = run_model(
        fit.model,
        fit.tensor(beta).expand(len(q), -1),
        torch.deg2rad(q[:, 45:48]),
        pose,
        q[:, 48:] / 1000,
    )
    joints = joints.numpy() / 1000
    marks = np.concatenate([z["predicted24"][:, :3], surface.numpy() / 1000], axis=1)
    track = dict(
        target24=z["target24_uncorrected"],
        marker_valid=z["marker_valid"],
        predicted24=marks,
    )
    passed, errors = gate_and_errors(track)
    marker = np.nanmean(errors, axis=1)
    edge = np.full(obs.work.shape, np.nan)
    spots = np.full_like(edge, np.nan)
    for c, cam in enumerate(obs.cameras):
        ids = np.flatnonzero(obs.work[:, c])
        if not len(ids):
            continue
        uv = project(mesh.numpy()[ids], obs.rt[c], cam, obs.side)
        mp = project(marks[ids], obs.rt[c], cam, obs.side)
        for i, verts, points in zip(ids, uv, mp):
            feature = obs.views[i][c]
            edge[i, c] = contour_error(verts, z["faces"], feature)
            spots[i, c] = np.linalg.norm(
                points[feature["ids"]] - feature["spots"], axis=1
            ).mean()
    hyper, zig = flags(signed_flex(joints, True))
    tips = (
        np.linalg.norm(joints[:, TIPS] - z["tip_reference_m"], axis=-1) * 1000
        > z["tip_cap_per_pose_mm"][:, None]
    ).any(1)
    return dict(
        cost=physical_score(edge, spots, marker, obs.work),
        contour_px=edge,
        spot_px=spots,
        nokov_mm=marker,
        diagnostics=dict(
            pass_surface=100 * passed.mean(),
            tip_guard=100 * tips.mean(),
            hyperextension=100 * hyper.mean(),
            reverse_bend=100 * zig.mean(),
        ),
    )


def scan(obs, z, default):
    rows = {}
    n = len(obs.work)
    mount_digest = fingerprint([z[k] for k in MOUNTS])
    if n:
        fit = fit_context(z)

    def sample(grid):
        for value in grid:
            if value not in rows and n:
                rows[value] = evaluate(obs, fit, z, value)
        costs = (
            np.stack([rows[v]["cost"] for v in grid], axis=-1)
            if n
            else np.empty((0, 4, len(grid)))
        )
        return decide(costs, default, grid)

    coarse = sample(COARSE)
    grid = (
        refine_grid(coarse["minimum_mm"])
        if coarse["minimum_mm"] is not None
        else COARSE
    )
    result = sample(grid)
    assert mount_digest == fingerprint([z[k] for k in MOUNTS])
    result.update(
        recording=obs.group,
        hand=obs.hand,
        selected_sync=z["pair_indices"].tolist(),
        eligible_before_rgb=obs.eligible,
        mount_sha256=mount_digest,
        camera_frames=[
            {str(c): f["ordinal"] for c, f in vs.items()} for vs in obs.views
        ],
        components={},
        diagnostics={},
        camera_components={},
    )
    for k in ("contour_px", "spot_px", "nokov_mm"):
        result["components"][k] = [
            float(np.nanmean(rows[v][k])) if n else None for v in grid
        ]
        if k != "nokov_mm":
            result["camera_components"][k] = [
                [
                    float(rows[v][k][obs.work[:, c], c].mean())
                    if obs.work[:, c].any()
                    else None
                    for v in grid
                ]
                for c in range(4)
            ]
    for k in ("pass_surface", "tip_guard", "hyperextension", "reverse_bend"):
        result["diagnostics"][k] = [
            float(rows[v]["diagnostics"][k]) if n else None for v in grid
        ]
    return result


def write_result(dest, result):
    dest.mkdir(exist_ok=True, parents=True)
    stem = dest / f"mcp_auto_1dof_{result['hand']}"
    tmp = stem.with_suffix(".writing")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(stem.with_suffix(".json"))
    save_curves(stem, result)


def measure(group, hand, default, dest):
    obs = collect(group, hand)
    result = scan(obs, obs.z, default)
    write_result(dest, result)
    return result
