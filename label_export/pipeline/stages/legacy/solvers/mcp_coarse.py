"""Three independent stage-08 calibrations on a common sample of training poses."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from anatomy_common import flags, gate_and_errors, signed_flex
import fit_outward as solver
from mcp_measure import MOUNTS, TIPS, collect, fingerprint
from observations import project
from recordings.mcp_tiers import TIERS, fallback, physical_metrics, select


@torch.no_grad()
def fit_tier(fit, z, distance):
    beta, relative, palm = solver.palm_calibration(fit, z["betas"], distance)
    # prepare reinstalls the unchanged stage-07 mounts and computes this tier's pose seed.
    seed = solver.prepare(fit, z, beta, relative)
    mounts, details = solver.fit_surface_patches(fit, z, seed, beta)
    np.testing.assert_array_equal(
        mounts["mcp_mount_calibration_sync"], z["pair_indices"]
    )
    solver.apply_mounts(fit, {**z, **mounts, "betas": beta})
    q = solver.fit_fingers(fit, z, seed, np.arange(len(seed)))
    joints, surface, *_ = fit.kin.evaluate(q)
    marks = np.concatenate(
        (z["predicted24"][:, :3], surface.cpu().numpy() / 1000), axis=1
    )
    audit = dict(
        initial_mount_sha256=fingerprint([z[k] for k in MOUNTS]),
        calibrated_mount_sha256=fingerprint([mounts[k] for k in MOUNTS]),
        calibration_frames=len(seed),
        calibrated_markers=details,
        achieved_outward_mm=palm["achieved_outward_mm"],
    )
    return joints.cpu().numpy() / 1000, marks, audit


def measurements(obs, z, joints, marks):
    spots = np.full((*obs.work.shape, 24), np.nan)
    visible = np.zeros_like(obs.work)
    for c, camera in enumerate(obs.cameras):
        ids = np.flatnonzero(obs.work[:, c])
        if not len(ids):
            continue
        uv = project(marks[ids], obs.rt[c], camera, obs.side)
        xy = project(joints[ids], obs.rt[c], camera, obs.side)
        visible[ids, c] = ((xy >= 0) & (xy < np.array(camera.image_size))).all(
            axis=(1, 2)
        )
        for frame, points in zip(ids, uv):
            view = obs.views[frame][c]
            idx = view["ids"]
            spots[frame, c, idx] = np.linalg.norm(points[idx] - view["spots"], axis=1)
    errors = np.linalg.norm(marks - z["target24_uncorrected"], axis=2) * 1000
    errors = np.where(z["marker_valid"], errors, np.nan)
    surface_ok, _ = gate_and_errors({**z, "predicted24": marks})
    hyper, zig = flags(signed_flex(joints, True))
    drift = np.linalg.norm(joints[:, TIPS] - z["tip_reference_m"], axis=2).max(1) * 1000
    return (
        spots,
        errors,
        dict(
            retained_work_views_proxy=int((visible & surface_ok[:, None]).sum()),
            clear_work_views=int(obs.work.sum()),
            tip_over_cap_frames=int((drift > z["tip_cap_per_pose_mm"]).sum()),
            hyper_rate=float(hyper.mean()),
            zig_rate=float(zig.mean()),
        ),
    )


def measure(group, hand, default, dest):
    start = perf_counter()
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    stem = dest / f"mcp_coarse_3tier_{hand}"
    obs = collect(group, hand, exclude_isolated=True)
    z = obs.z
    times = z["pair_indices"]
    result = dict(
        group=group,
        hand=hand,
        default_mm=default,
        times=times.tolist(),
        work_views_by_camera=obs.work.sum(axis=0).tolist(),
        eligible_frames=obs.eligible,
        collection_seconds=perf_counter() - start,
        tiers=[],
    )
    if len(times) != 64:
        result.update(fallback(default, "insufficient_clear_training_frames"))
    else:
        with np.load(solver.base_path(group, hand)) as archive:
            indices = np.searchsorted(archive["pair_indices"], times)
            np.testing.assert_array_equal(archive["pair_indices"][indices], times)
            for key in ("target24", "isolated_pose", "marker_error_mm"):
                z[key] = archive[key][indices]
            z["marker_names"] = archive["marker_names"]
        with TemporaryDirectory(prefix="mcp_bounds_") as folder:
            fit = solver.Fit(group, hand, bounds_folder=Path(folder))
        indices = np.searchsorted(fit.ts, times)
        np.testing.assert_array_equal(fit.ts[indices], times)
        fit.ts = times
        fit.targets, fit.valid, fit.tip = (
            x[indices] for x in (fit.targets, fit.valid, fit.tip)
        )
        if fit.dev.type == "cuda":
            torch.cuda.synchronize(fit.dev)
        result["setup_seconds"] = perf_counter() - start - result["collection_seconds"]
        spots, markers = [], []
        for distance in TIERS:
            tic = perf_counter()
            joints, marks, audit = fit_tier(fit, z, distance)
            optical, residual, diagnostic = measurements(obs, z, joints, marks)
            spots.append(optical)
            markers.append(residual)
            metrics = physical_metrics(optical, residual, obs.work)
            row = dict(
                mm=distance,
                **metrics,
                diagnostics=diagnostic,
                calibration=audit,
                seconds=perf_counter() - tic,
            )
            result["tiers"].append(row)
            print(group, hand, distance, metrics, f"{row['seconds']:.2f}s", flush=True)
        tic = perf_counter()
        spots, markers = np.stack(spots), np.stack(markers)
        result.update(select(spots, markers, obs.work, default))
        result["decision_seconds"] = perf_counter() - tic
        result["spot_observations"] = int(np.isfinite(spots[0]).sum())
        result["nokov_observations"] = int(np.isfinite(markers[0]).sum())
        np.savez_compressed(
            stem.with_suffix(".npz"),
            tiers=TIERS,
            times=times,
            work=obs.work,
            spots_px=spots,
            nokov_mm=markers,
        )
    result["selection_seconds"] = perf_counter() - start
    stem.with_suffix(".json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    return result
