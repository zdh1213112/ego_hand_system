"""Measure a clock offset with physical glove markers in the four original fisheye images."""

import csv
import json
from pathlib import Path
import warnings

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


class InsufficientMotion(ValueError):
    """The available physical observations cannot certify an optical clock."""


def quiet_median(values, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(values, axis=axis)


def interpolate(times, points, targets):
    targets = np.asarray(targets)
    i = np.clip(np.searchsorted(times, targets, side="right") - 1, 0, len(times) - 2)
    gap = times[i + 1] - times[i]
    fraction = (targets - times[i]) / gap
    shape = targets.shape + (1,) * (points.ndim - 1)
    result = points[i] + fraction.reshape(shape) * (points[i + 1] - points[i])
    result[(fraction < 0) | (fraction > 1) | (gap > 0.050)] = np.nan
    return result


def hand_track(nokov, raw_origin, scale, field, rigid_body):
    xyz = ["x_mm", "y_mm", "z_mm"]
    quat = ["qx", "qy", "qz", "qw"]
    p = pd.read_csv(
        nokov / "nokov_rigid_bodies.csv",
        usecols=[field, "valid_numeric", "rigid_body_name", *xyz, *quat],
    )
    p = (
        p[(p.valid_numeric == 1) & (p.rigid_body_name == rigid_body)]
        .drop_duplicates(field)
        .set_index(field)
        .sort_index()
    )
    assets = json.loads((nokov / "asset_descriptions.json").read_text())["marker_sets"]
    sides = {}
    for s, hand in enumerate(("left", "right")):
        names = [n for n in assets if n.startswith(hand + "_hand")]
        if len(names) == 1 and len(assets[names[0]]) == 24:
            sides[names[0]] = s
    if not sides:
        raise ValueError("No measured 24-marker glove for optical synchronization")
    m = pd.read_csv(
        nokov / "nokov_markers.csv",
        usecols=[field, "valid", "markerset_name", "marker_index", *xyz],
    )
    m = m[(m.valid == 1) & m.markerset_name.isin(sides) & m.marker_index.between(0, 23)]
    ids = p.index.get_indexer(m[field])
    keep = ids >= 0
    points = np.full((len(p), 48, 3), np.nan)
    points[ids[keep], (24 * m.markerset_name.map(sides) + m.marker_index)[keep]] = (
        m.loc[keep, xyz].to_numpy() * 0.001
    )
    # Both measurements use the same optical capture epoch. Undo head motion before interpolation.
    q = p[quat].to_numpy()
    good = np.isfinite(q).all(1) & (np.linalg.norm(q, axis=1) > 0.5)
    points = np.einsum(
        "nji,nkj->nki",
        Rotation.from_quat(q[good]).as_matrix(),
        points[good] - p.loc[good, xyz].to_numpy()[:, None] * 0.001,
    )
    return (p.index.to_numpy()[good] - raw_origin) * scale, points


def camera_geometry(native):
    calibrations = [
        json.loads((native / f"calibration/camera{c}.json").read_text())
        for c in range(4)
    ]
    base = np.asarray(calibrations[0]["T_base_camera"])
    return [
        (
            np.linalg.solve(d["T_base_camera"], base),
            np.asarray(d["K"]),
            np.asarray(d["distortion"]),
        )
        for d in calibrations
    ]


def project(points, mount, camera):
    cam, K, distortion = camera
    T = cam @ mount
    xyz = points.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
    valid = np.isfinite(xyz).all(1) & (xyz[:, 2] > 0.04)
    pixels = np.full((len(xyz), 2), np.nan)
    if valid.any():
        pixels[valid] = cv2.fisheye.projectPoints(
            xyz[valid, None], np.zeros(3), np.zeros(3), K, distortion
        )[0][:, 0]
    return pixels.reshape((*points.shape[:-1], 2))


def sample_frames(times, points, stamp, b):
    before = interpolate(times, points, stamp + b - 0.030)
    after = interpolate(times, points, stamp + b + 0.030)
    velocity = np.linalg.norm(after - before, axis=-1) / 0.060
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        speed = np.nanpercentile(velocity, 75, axis=1)
    interior = (
        (stamp + b > times[0] + 0.35)
        & (stamp + b < times[-1] - 0.35)
        & np.isfinite(speed)
    )
    fast = []
    slow = []
    for window in np.array_split(
        np.flatnonzero(interior), min(96, max(12, int((stamp[-1] - stamp[0]) * 1.25)))
    ):
        if len(window) < 4:
            continue
        fast.append(int(window[np.argmax(speed[window])]))
        slow.append(int(window[np.argmin(speed[window])]))
    cal = sorted({i for i in slow[::2] if all(abs(i - j) >= 3 for j in fast)})
    if len(cal) < 8 or len(fast) < 18:
        raise InsufficientMotion(
            "Insufficient separated slow/fast frames for the optical clock"
        )
    return cal, fast


def read_spots(native, cameras, seed, sample, by_cam, frames, times, points, b):
    import yaml
    from v4.optics import peaks

    config = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "defaults.yaml").read_text()
    )["v4"]["optics"].copy()
    # The seed is coarse; the ROI must contain the entire search interval.
    config["roi_padding_px"] = 80
    result = {}
    for c, camera in enumerate(cameras):
        cap = cv2.VideoCapture(
            str(native / f"cameras/camera{c}/video.mp4"),
            cv2.CAP_FFMPEG,
            [cv2.CAP_PROP_N_THREADS, 1],
        )
        try:
            ordinal = 0
            for i in sample:
                target = int(frames[i, c])
                if target < ordinal:
                    raise ValueError(f"Nonmonotonic camera{c} exposure index {target}")
                while ordinal < target:
                    if not cap.grab():
                        raise IOError(f"Missing cam{c} exposure at {ordinal}")
                    ordinal += 1
                ok, image = cap.read()
                if not ok:
                    raise IOError(f"Missing cam{c} exposure at {target}")
                ordinal += 1
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                xyz = interpolate(times, points, np.array([by_cam[i, c] + b]))[0]
                uv = project(xyz, seed, camera)
                for s in range(2):
                    measured = peaks(gray, [uv[s * 24 : s * 24 + 24]], config)
                    if len(measured) >= 3:
                        result[i, c, s] = measured
        finally:
            cap.release()
    return result


def spatial_mount(xyz, observations, cal, cameras, seed):
    """Estimate one rigid mount on slow frames. Never refit it during a time scan."""
    mount = seed.copy()
    for limit in (30.0, 15.0, 9.0):
        pairs = [[] for _ in cameras]
        targets = [[] for _ in cameras]
        for (i, c, s), dots in observations.items():
            if i not in cal:
                continue
            body = xyz[i, c, s * 24 : s * 24 + 24]
            uv = project(body, mount, cameras[c])
            valid = np.isfinite(uv).all(1)
            body = body[valid]
            uv = uv[valid]
            if len(uv) < 5:
                continue
            shift = np.zeros(2)
            if limit > 20:
                diff = (dots[None, :, :] - uv[:, None, :]).reshape(-1, 2)
                bins, counts = np.unique(
                    np.rint(diff[(np.abs(diff) < 40).all(1)] / 4).astype(int),
                    axis=0,
                    return_counts=True,
                )
                if len(bins):
                    shift = bins[np.argmax(counts)] * 4.0
            dist, match = cKDTree(dots).query(uv + shift, k=2)
            owner = cKDTree(uv + shift).query(dots)[1]
            accept = (
                (dist[:, 0] < min(9.0, limit))
                & (dist[:, 1] - dist[:, 0] > 2)
                & (owner[match[:, 0]] == np.arange(len(uv)))
            )
            if accept.sum() >= 3:
                pairs[c].extend(body[accept])
                targets[c].extend(dots[match[accept, 0]])
        if sum(map(len, targets)) < 80:
            raise InsufficientMotion(
                "Insufficient independent mount targets on slow frames"
            )

        def residual(p):
            correction = np.eye(4)
            correction[:3, :3] = Rotation.from_rotvec(p[:3]).as_matrix()
            correction[:3, 3] = p[3:]
            errors = [
                project(np.asarray(x), correction @ mount, cam) - y
                for x, y, cam in zip(pairs, targets, cameras)
                if x
            ]
            return np.nan_to_num(np.concatenate(errors).ravel(), nan=100.0)

        fit = least_squares(
            residual,
            np.zeros(6),
            loss="soft_l1",
            f_scale=3.0,
            max_nfev=35,
            bounds=(
                -np.array([0.08] * 3 + [0.035] * 3),
                np.array([0.08] * 3 + [0.035] * 3),
            ),
        )
        correction = np.eye(4)
        correction[:3, :3] = Rotation.from_rotvec(fit.x[:3]).as_matrix()
        correction[:3, 3] = fit.x[3:]
        mount = correction @ mount
    return mount


def make_curves(native, nokov, seed_file, mapping, gyro_b, accel_b):
    native = Path(native)
    with (native / "multiview_frames.csv").open() as f:
        rows = list(csv.DictReader(f))
    stamp = np.array(
        [[int(row[f"camera{c}_timestamp_ns"]) for c in range(4)] for row in rows],
        np.int64,
    )
    stamp = (stamp - mapping["ego_origin_timestamp_ns"]) * 1e-9
    frames = np.array(
        [[int(row[f"camera{c}_frame_index"]) for c in range(4)] for row in rows]
    )
    t, pts = hand_track(
        nokov,
        mapping["nokov_origin_timestamp_raw"],
        mapping["nokov_seconds_per_timestamp_unit"],
        mapping["nokov_origin_field"],
        mapping["rigid_body"],
    )
    cameras = camera_geometry(native)
    seed = np.asarray(json.loads(Path(seed_file).read_text())["T_cam0_head"])
    cal, fast = sample_frames(t, pts, stamp[:, 0], gyro_b)
    spots = read_spots(
        native, cameras, seed, sorted(set(cal + fast)), stamp, frames, t, pts, gyro_b
    )
    mount = spatial_mount(
        interpolate(t, pts, stamp + gyro_b), spots, set(cal), cameras, seed
    )
    # Include the accelerometer candidate when locally plausible. The gyro region remains a separate hypothesis for distant peaks.
    centers = (
        [gyro_b]
        if not np.isfinite(accel_b) or abs(accel_b - gyro_b) < 0.1
        else [gyro_b, accel_b]
    )
    grid = np.unique(
        np.concatenate(
            [
                np.round(center + np.arange(-0.25, 0.2501, 0.002), 6)
                for center in centers
            ]
        )
    )
    # Each sample/landmark is scored against the very same DoG detections at every offset.
    scores = np.full((len(fast), 4, len(grid)), np.nan)
    support = np.zeros((len(fast), 4), int)
    for k, i in enumerate(fast):
        for c, cam in enumerate(cameras):
            xyz = interpolate(t, pts, stamp[i, c] + grid)
            uv = project(xyz, mount, cam)
            joint_errors = []
            for s in (0, 1):
                dots = spots.get((i, c, s))
                if dots is None:
                    continue
                q = uv[:, 24 * s : 24 * s + 24]
                finite = np.isfinite(q).all(-1)
                dist = np.full(finite.shape, 25.0)
                dist[finite] = np.minimum(25.0, cKDTree(dots).query(q[finite])[0])
                # Fixed visibility set across offsets, with enough measured motion for a clock observation.
                center = np.argmin(abs(grid - gyro_b))
                lo = np.argmin(abs(grid - gyro_b + 0.033))
                hi = np.argmin(abs(grid - gyro_b - 0.033))
                moving = np.linalg.norm(q[hi] - q[lo], axis=-1) > 2.0
                usable = (dist.min(0) < 5.0) & moving & finite[center]
                if usable.any():
                    joint_errors.append(dist[:, usable])
            if joint_errors:
                errors = np.concatenate(joint_errors, axis=1)
                if errors.shape[1] >= 3:
                    scores[k, c] = np.median(errors, axis=1)
                    support[k, c] = errors.shape[1]
    return grid, scores, support, np.asarray(fast), stamp[fast, 0], mount, cal
