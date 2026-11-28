"""Decisions for a recording-wide MCP shift from paired physical measurements."""

import csv
import numpy as np

COARSE = np.arange(-1.5, 4.51, 0.75)
MIN_FRAMES = 48
MIN_CAMERA_FRAMES = 6
SHOULDER_MM = 0.75
NOISE_FLOOR = 0.10
MAX_CAMERA_SPREAD_MM = 1.0


def refine_grid(center):
    adjacent = center + np.array([-0.5, -0.25, 0.25, 0.5])
    return np.unique(
        np.r_[COARSE, adjacent[(adjacent > COARSE[0]) & (adjacent < COARSE[-1])]]
    )


def physical_score(contour_px, spots_px, nokov_mm, work):
    """Dimensionless equally weighted terms, scaled by 1 px, 1 px and 1 mm."""
    return np.where(work, (contour_px + spots_px + nokov_mm[:, None]) / 3.0, np.nan)


def work_cameras(times, side, work_mask=None, held_mask=None):
    """A camera reserved for any digit is excluded from the entire hand measurement."""
    time = np.asarray(times, dtype=int)
    if work_mask is None:
        return np.arange(4)[None, :] != ((time + side) % 4)[:, None]
    allowed = work_mask.any(axis=-1) & ~held_mask.any(axis=-1)
    # If all four are working views and none is reserved, reserve one before reading RGB.
    full = np.flatnonzero(allowed.all(axis=1))
    allowed[full, (time[full] + side) % 4] = False
    return allowed


def decide(costs, default, grid):
    costs = np.asarray(costs, dtype=float)
    grid = np.asarray(grid, dtype=float)
    if (
        costs.ndim != 3
        or costs.shape[1:] != (4, len(grid))
        or not np.all(np.diff(grid) > 0)
    ):
        raise ValueError(
            "Expected increasing distances and time × camera × distance measurements"
        )
    valid = np.isfinite(costs).all(axis=2)
    if not np.array_equal(
        np.isfinite(costs), np.broadcast_to(valid[..., None], costs.shape)
    ):
        raise ValueError("Physical observations must be identical at every distance")
    counts = valid.sum(0)
    active = np.flatnonzero(counts >= MIN_CAMERA_FRAMES)
    supported = active if len(active) else np.flatnonzero(counts)
    cameras = [costs[valid[:, c], c].mean(0) if counts[c] else None for c in range(4)]
    curve = np.mean([cameras[c] for c in supported], axis=0) if len(supported) else None
    best = int(np.argmin(curve)) if curve is not None else None
    minimum = float(grid[best]) if best is not None else None
    minima = [float(grid[np.argmin(v)]) if v is not None else None for v in cameras]
    spread = float(np.ptp([minima[c] for c in active])) if len(active) else None
    reasons = []
    if len(costs) < MIN_FRAMES or len(active) < 2:
        reasons.append("insufficient_frames_or_cameras")
    if spread is not None and spread > MAX_CAMERA_SPREAD_MM:
        reasons.append("camera_minima_disagree")
    shoulders = {}
    if best is not None:
        if best in (0, len(grid) - 1):
            reasons.append("boundary_minimum")
        rng = np.random.default_rng(3107)
        starts = rng.integers(len(costs), size=(2000, (len(costs) + 1) // 2))
        ids = np.stack([starts, (starts + 1) % len(costs)], axis=-1).reshape(2000, -1)[
            :, : len(costs)
        ]
        for key, direction in [("lower", -1), ("upper", 1)]:
            dist = direction * (grid - minimum)
            if not (dist > 0).any():
                continue
            outside = np.flatnonzero(dist >= min(SHOULDER_MM, dist.max()))
            j = outside[np.argmin(dist[outside])]
            dif = costs[:, supported, j] - costs[:, supported, best]
            sample = dif[ids]
            n = np.isfinite(sample).sum(1)
            good = (n > 0).all(1)
            boot = (np.nansum(sample[good], axis=1) / n[good]).mean(1)
            ci = (
                np.percentile(boot, [2.5, 97.5]).tolist() if len(boot) >= 1000 else None
            )
            shoulders[key] = dict(
                at_mm=float(grid[j]), rise=float(curve[j] - curve[best]), ci95=ci
            )
            if ci is None or ci[0] <= NOISE_FLOOR:
                reasons.append(key + "_shoulder_within_noise")
            if np.min(curve[outside]) <= curve[best] + NOISE_FLOOR:
                if "flat_or_competing_minimum" not in reasons:
                    reasons.append("flat_or_competing_minimum")
    fallback = bool(reasons)
    warning = fallback or minimum < -0.5
    if not fallback and warning:
        reasons.append("negative_mount_or_model_bias")
    return dict(
        status="fallback_to_default" if fallback else "adopted",
        manual_review_warning=warning,
        reasons=reasons,
        default_mm=float(default),
        effective_mm=float(default if fallback else max(0, minimum)),
        minimum_mm=minimum,
        grid_mm=grid.tolist(),
        total_cost=curve.tolist() if curve is not None else [None] * len(grid),
        camera_cost=[
            v.tolist() if v is not None else [None] * len(grid) for v in cameras
        ],
        frame_count=len(costs),
        camera_counts=counts.tolist(),
        camera_minima_mm=minima,
        camera_spread_mm=spread,
        shoulders=shoulders,
    )


def save_curves(stem, result):
    from matplotlib.figure import Figure

    grid = result["grid_mm"]
    series = {
        "score": result["total_cost"],
        **{f"camera{c}_score": y for c, y in enumerate(result["camera_cost"])},
        **result["components"],
        **result["diagnostics"],
    }
    with stem.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["delta_mm", *series])
        writer.writerows(zip(grid, *series.values()))
    fig = Figure(figsize=(9, 8), layout="constrained")
    axes = fig.subplots(3, 1, sharex=True)
    for axis, mapping, ylabel in [
        (axes[0], dict(list(series.items())[:5]), "Physical cost"),
        (axes[1], result["components"], "px or mm"),
        (axes[2], result["diagnostics"], "Percent"),
    ]:
        for key, values in mapping.items():
            if any(v is not None for v in values):
                axis.plot(grid, values, ".-", label=key)
        if result["minimum_mm"] is not None:
            axis.axvline(result["minimum_mm"], color="gray", ls=":")
        axis.set_ylabel(ylabel)
        if axis.lines:
            axis.legend(fontsize=7, ncol=4)
    axes[0].set_title(f"{result['recording']} {result['hand']}    {result['status']}")
    if result["manual_review_warning"]:
        axes[0].title.set_bbox(dict(facecolor="#ffdf83", edgecolor="none"))
    axes[2].set_xlabel("Candidate MCP shift (mm)")
    fig.savefig(stem.with_suffix(".png"), dpi=130)
