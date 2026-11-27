"""Estimate and independently validate an EGO-to-NOKOV clock from measured motion."""

from pathlib import Path

import numpy as np
from scipy.signal import butter, savgol_filter, sosfiltfilt
from scipy.spatial.transform import Rotation

if __package__:
    from . import sync_optical as optical
else:
    import sync_optical as optical


def motion_energy(times, vectors, origin, rate, *, gyro=None):
    """Band-limit acceleration before taking its norm. Never differentiate across gaps."""
    t = times - origin
    grid = np.arange(0, max(0, t[-1]), 1 / rate)
    signal = np.full(len(grid), np.nan)
    filt = butter(3, [0.45, 5.0], btype="bandpass", fs=rate, output="sos")
    for section in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 0.05) + 1):
        if len(section) < 20:
            continue
        where = np.flatnonzero((grid >= t[section[0]]) & (grid <= t[section[-1]]))
        if len(where) < 2 * rate:
            continue
        v = np.column_stack(
            [np.interp(grid[where], t[section], x[section]) for x in vectors.T]
        )
        if gyro is None:
            v = savgol_filter(v, 15, 3, deriv=2, delta=1 / rate, axis=0)
        else:
            gt, omega = gyro
            w = np.column_stack(
                [np.interp(grid[where], gt - origin, x) for x in omega.T]
            )
            rotations = np.empty((len(w), 3, 3))
            rotations[0] = np.eye(3)
            increments = Rotation.from_rotvec((w[:-1] + w[1:]) / (2 * rate)).as_matrix()
            for i, delta in enumerate(increments):
                rotations[i + 1] = rotations[i] @ delta
            v = np.einsum("nij,nj->ni", rotations, v)
        dynamic = sosfiltfilt(filt, v, axis=0)
        # Filtering transients at recording boundaries and gaps have no clock evidence.
        margin = int(0.5 * rate)
        signal[where[margin:-margin]] = np.linalg.norm(dynamic[margin:-margin], axis=1)
    return signal


def acceleration_peak(
    ego_time, accel, gyro_time, gyro, nokov_time, xyz_m, max_shift, minimum, gyro_b
):
    rate = 100
    e = motion_energy(ego_time, accel, 0.0, rate, gyro=(gyro_time, gyro))
    n = motion_energy(nokov_time, xyz_m, 0.0, rate)
    offsets = np.arange(-round(max_shift * rate), round(max_shift * rate) + 1)
    corr = np.full(len(offsets), np.nan)
    for k, shift in enumerate(offsets):
        i, j = max(-shift, 0), max(shift, 0)
        size = min(len(e) - i, len(n) - j)
        if size < minimum * rate:
            continue
        x, y = e[i : i + size], n[j : j + size]
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < minimum * rate:
            continue
        x, y = x[mask], y[mask]
        x = x - x.mean()
        y = y - y.mean()
        norm = np.linalg.norm(x) * np.linalg.norm(y)
        if norm > 1e-10:
            corr[k] = x @ y / norm
    valid = np.isfinite(corr)
    if not valid.any():
        return {
            "b_s": None,
            "correlation": None,
            "near_gyro_b_s": None,
            "near_gyro_correlation": None,
        }
    offsets = offsets / rate
    peak = int(np.nanargmax(corr))
    local = valid & (abs(offsets - gyro_b) <= 0.25)
    j = np.where(local)[0][np.argmax(corr[local])] if local.any() else peak
    return {
        "b_s": float(offsets[peak]),
        "correlation": float(corr[peak]),
        "near_gyro_b_s": float(offsets[j]),
        "near_gyro_correlation": float(corr[j]),
    }


def frame_ci(values):
    # Adjacent fast samples can share a gesture. Resample adjacent pairs together.
    v = np.asarray(values)
    v = v[np.isfinite(v)]
    if len(v) < 6:
        return [None, None]
    rng = np.random.default_rng(24117)
    starts = rng.integers(len(v), size=(2000, (len(v) + 1) // 2))
    sample = np.stack((starts, (starts + 1) % len(v)), axis=-1).reshape(2000, -1)[
        :, : len(v)
    ]
    return np.quantile(np.median(v[sample], axis=1), [0.025, 0.975]).tolist()


def at(grid, curves, target):
    targets = np.broadcast_to(target, (len(curves),))
    value = np.array(
        [
            np.interp(t, grid, c, left=np.nan, right=np.nan)
            for t, c in zip(targets, curves)
        ]
    )
    # Separate IMU hypotheses can leave an unsampled gap in the clock scan.
    hi = np.clip(np.searchsorted(grid, targets), 1, len(grid) - 1)
    missing = (
        (grid[hi] - grid[hi - 1] > 0.005)
        & (targets > grid[hi - 1])
        & (targets < grid[hi])
    )
    value[missing] = np.nan
    return value


def decide(grid, scores, times, gyro_b, gyro_corr, accel):
    """Use alternating time bins for selection and validation, with four-camera frame weights."""
    median = optical.quiet_median
    curves = median(scores, axis=1)
    valid = np.isfinite(scores[:, :, 0]).sum(1) >= 2
    if valid.sum() < 24 or not np.all(np.isfinite(scores[:, :, 0]).sum(0) >= 5):
        raise optical.InsufficientMotion(
            "Insufficient multi-camera motion for independent time validation"
        )
    curves = curves[valid]
    t = times[valid]
    selection = np.arange(len(t)) % 2 == 0
    confirm = ~selection
    thirds = np.digitize(t, np.linspace(times.min(), times.max(), 4)[1:3])

    def best(mask):
        return float(grid[np.nanargmin(median(curves[mask], axis=0))])

    b = best(selection)
    independent_b = best(confirm)
    parts = [thirds == j for j in range(3)]
    if min(p.sum() for p in parts) < 4:
        raise optical.InsufficientMotion(
            "Insufficient early, middle or late optical clock evidence"
        )
    part_b = [best(mask) for mask in parts]
    part_t = [float(np.median(t[mask])) for mask in parts]
    drift = part_b[-1] - part_b[0]
    dt = part_t[-1] - part_t[0]
    a = 1.0
    reason = (
        "early/late separation below 3 ms"
        if abs(drift) < 0.003
        else "no independently supported monotonic drift"
    )
    candidate_ppm = None
    affine_gain = None
    if (
        abs(drift) >= 0.003
        and (part_b[1] - part_b[0]) * (part_b[2] - part_b[1]) > 0
        and all((p & selection).sum() >= 3 for p in parts)
    ):
        x = [np.median(t[p & selection]) for p in parts]
        y = [best(p & selection) for p in parts]
        slope, intercept = np.polyfit(x, y, 1)
        trial = intercept + slope * t[confirm]
        gain = at(grid, curves[confirm], b) - at(grid, curves[confirm], trial)
        affine_gain = frame_ci(gain)
        candidate_ppm = float(slope * 1e6)
        if (
            affine_gain[0] is not None
            and affine_gain[0] > 0
            and min(trial) >= min(grid) + 0.033
            and max(trial) <= max(grid) - 0.033
        ):
            a = float(1 + slope)
            b = float(intercept)
            reason = "monotonic drift, independent paired affine improvement"
    center = b + (a - 1) * t[confirm]
    base = at(grid, curves[confirm], center)
    rises = []
    cis = []
    raw = []
    for shift in [-0.033, 0.033]:
        displaced = at(grid, curves[confirm], center + shift)
        raw.append(float(median(displaced)))
        dif = displaced - base
        rises.append(float(median(dif)))
        cis.append(frame_ci(dif))
    opt = float(np.median(center))
    valley = float(median(base))
    far = np.abs(grid - opt) >= 0.066
    rival = float(grid[far][np.nanargmin(median(curves[selection], axis=0)[far])])
    rival_ci = frame_ci(at(grid, curves[confirm], rival) - base)
    agree_gyro = abs(opt - gyro_b) <= 0.125
    agree_accel = (
        accel["correlation"] is not None
        and accel["correlation"] >= 0.25
        and abs(opt - accel["b_s"]) <= 0.125
    )
    evidence = {
        "four_cameras": True,
        "interior": bool(
            min(center) > min(grid) + 0.033 and max(center) < max(grid) - 0.033
        ),
        "repeatable_within_one_frame": abs(independent_b - opt) <= 0.033,
        "two_supported_flanks": all(
            np.isfinite(v) and (v >= 1.5 or (ci[0] is not None and ci[0] > 0))
            for v, ci in zip(rises, cis)
        ),
        "no_competing_valley": rival_ci[0] is not None and rival_ci[0] > 0,
        "imu_agreement": bool(agree_gyro and agree_accel),
    }
    return dict(
        a=a,
        b_s=b,
        confidence="strong" if all(evidence.values()) else "weak",
        gates=evidence,
        gyro=dict(b_s=gyro_b, correlation=gyro_corr),
        acceleration=accel,
        drift=dict(
            third_b_s=part_b,
            third_center_s=part_t,
            late_minus_early_ms=drift * 1000,
            ppm=drift / dt * 1e6,
            affine_candidate_ppm=candidate_ppm,
            affine_gain_ci_px=affine_gain,
            decision=reason,
        ),
        optical=dict(
            valley_px=valley,
            old_gyro_px=float(median(at(grid, curves[confirm], gyro_b))),
            shifted_valley_px=raw,
            paired_rise_px=rises,
            rise_ci95_px=cis,
            rival_b_s=rival,
            rival_gain_ci_px=rival_ci,
            independent_best_b_s=independent_b,
            valid_frames=int(len(t)),
            validation_frames=int(confirm.sum()),
            valid_frames_per_camera=np.isfinite(scores[:, :, 0]).sum(0).tolist(),
            policy="alternating fast time bins, equal camera/frame weights, fixed slow-frame mount; paired two-frame block bootstrap (2000); both flanks >=1.5 px or lower CI >0, rival >=66 ms excluded, independent minima within 33 ms, both IMU candidates within 125 ms",
        ),
    )


def measure(dataset, nokov, seed, mapping, gyro_b, gyro_corr, accel, out):
    import cv2

    cv2.setNumThreads(1)
    peak = (
        accel["b_s"]
        if accel["correlation"] is not None and accel["correlation"] >= 0.25
        else np.nan
    )
    try:
        return scan(dataset, nokov, seed, mapping, gyro_b, gyro_corr, accel, peak, out)
    except optical.InsufficientMotion as exc:
        return dict(
            a=1.0,
            b_s=gyro_b,
            confidence="weak",
            gates={"sufficient_optical_support": False},
            gyro=dict(b_s=gyro_b, correlation=gyro_corr),
            acceleration=accel,
            optical={"reason": str(exc)},
            drift={"decision": "insufficient optical support"},
        )


def scan(dataset, nokov, seed, mapping, gyro_b, gyro_corr, accel, peak, out):
    grid, scores, support, frames, times, mount, cal = optical.make_curves(
        dataset, nokov, seed, mapping, gyro_b, peak
    )
    path = Path(out) / "optical_clock_samples.npz"
    np.savez_compressed(
        path,
        grid=grid,
        scores=scores,
        support=support,
        frames=frames,
        time=times,
        mount=mount,
        cal=cal,
    )
    result = decide(grid, scores, times, gyro_b, gyro_corr, accel)
    result["optical"]["samples"] = path.name
    return result
