"""Measure NOKOV-guided spots once on the participating raw cameras."""
import csv
import json

import numpy as np

from .clear_spots import facing, match, status, surface_normals
from .gate import partition


def camera_spots(native, camera, calibration, transform, indices, side, targets, valid, normals):
    from observations import project, read_rgb
    from .preview import video

    guide = project(targets, transform, calibration, side)
    guide[~valid] = np.nan
    front = facing(targets, normals, transform, side)
    dots = np.full((len(indices), 20, 2), np.nan, dtype=np.float32)
    cap = video(native, camera)
    try:
        for i, frame in enumerate(indices):
            dots[i] = match(read_rgb(cap, frame), guide[i], front[i])
    finally:
        cap.release()
    return dots


def collect(geometry, side, times, targets, valid, normals, *, camera_tasks=None):
    from itertools import starmap
    native, cameras, transforms, frames = geometry
    jobs = [(native, c, cam, transforms[c], [int(frames[int(t)][f'camera{c}_frame_index']) for t in times],
             side, targets, valid, normals) for c, cam in enumerate(cameras)]
    return np.stack(list((camera_tasks or starmap)(camera_spots, jobs)), axis=1)


def errors(geometry, side, mounts, dots):
    from observations import project
    _, cameras, transforms, _ = geometry
    result = np.full(dots.shape[:-1], np.nan)
    for camera in range(4):
        predicted = project(mounts, transforms[camera], cameras[camera], side)
        result[:, camera] = np.linalg.norm(predicted - dots[:, camera], axis=-1)
    return result


AUDIT_FIELDS = ('stage', 'sync', 'side', 'digit', 'marker', 'camera', 'visible_views', 'before_px', 'after_px')


def write_holdout(path, stage, times, side, digits, counts, held, before, after):
    """Persist only independently held cameras. Two-view cases have no CSV rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(AUDIT_FIELDS)
        for i, camera, finger in zip(*np.nonzero(held)):
            for marker in np.flatnonzero(np.isfinite(after[i, camera, finger])):
                b = before[i, camera, finger, marker]
                writer.writerow((stage, int(times[i]), side, digits[finger], int(marker), camera,
                                 counts[i, finger], b if np.isfinite(b) else '', after[i, camera, finger, marker]))
    path.with_suffix('.json').write_text(json.dumps(dict(
        frame_digits=int(counts.size), two_view_unheld_count=int((counts == 2).sum()),
        indeterminate_count=int((counts < 2).sum()), held_count=int((counts >= 3).sum()))))


def clip_evidence(group, side, times, digit, data, alpha, targets, valid, triangles, audit_path):
    from observations import geometry
    geo = geometry(group)
    vertices = data[0.][1][:, triangles[1:]]
    normals = np.cross(vertices[:, :, 1] - vertices[:, :, 0], vertices[:, :, 2] - vertices[:, :, 0])
    dots = collect(geo, side, times, targets[:, 4:], valid[:, 4:], normals)
    digit_slice = slice(4 * digit, 4 * digit + 4)
    counts, work, held = partition(times, side, dots[:, :, None, digit_slice, :])
    records = []
    all_errors = []
    for fraction in (0., alpha):
        error = errors(geo, side, data[fraction][3][:, 4:], dots)[:, :, digit_slice]
        all_errors.append(error[:, :, None, :])
        clear = np.isfinite(error) & work[:, :, 0, None]
        records.append(dict(alpha=fraction, raw_spot_px=float(np.mean(error[clear])) if clear.any() else None,
                            spots=int(clear.sum()), views=int(clear.any(axis=(0, 2)).sum()),
                            per_frame=clear.sum(axis=(1, 2)).tolist()))
    write_holdout(audit_path, "fast", times, side, [digit], counts, held, *all_errors)
    old, new = records
    state = status(new['spots'], new['views'],
                   np.nan if new['raw_spot_px'] is None else new['raw_spot_px'],
                   np.nan if old['raw_spot_px'] is None else old['raw_spot_px'], fast=True)
    return records, state


def prepare(group, hand, dest, *, camera_tasks=None):
    from anatomy_common import OPT, paths, physical
    from fit_wide import HANDS, source_track
    from audit import sdk_in_fit_space
    from observations import geometry
    import warnings

    geo = geometry(group)
    side = HANDS.index(hand)
    with np.load(paths(group, hand)['soft35']) as z:
        times = z['pair_indices']
        soft = physical(z['joints'], hand)
        soft_mounts = z['predicted24'][:, 4:]
    with np.load(OPT[group] / 'skeleton/aligned_skeleton.npz') as z:
        np.testing.assert_equal(z['reference_timestamp_ns'],
                                [int(row['reference_timestamp_ns']) for _, row in sorted(geo[3].items())])
        sdk = sdk_in_fit_space(group, side, z['positions_cam0_m'][:, :, z['provisional21_indices']].astype(float),
                               z['marker24_cam0_m'].astype(float), times)
    with np.load(source_track(group, hand)) as z:
        np.testing.assert_array_equal(z['pair_indices'], times)
        wide = physical(z['joints'], hand)
        mounts = z['predicted24'][:, 4:]
        normals = surface_normals(z['vertices'], z['faces'], z['attachment_faces'])
        dots = collect(geo, side, times, z['target24'][:, 4:], z['marker_valid'][:, 4:], normals, camera_tasks=camera_tasks)
    visible_views, work, held = partition(times, side, dots.reshape(-1, 4, 5, 4, 2))
    wide_errors = errors(geo, side, mounts, dots).reshape(-1, 4, 5, 4)
    soft_errors = errors(geo, side, soft_mounts, dots).reshape(-1, 4, 5, 4)
    write_holdout(dest / f'{hand}_gate_observed.csv', 'observed', times, side, range(5), visible_views,
                  held, soft_errors, wide_errors)
    wide_errors = np.where(work[..., None], wide_errors, np.nan)
    soft_errors = np.where(work[..., None], soft_errors, np.nan)
    clear = np.isfinite(wide_errors)
    count = clear.sum(axis=(1, 3))
    views = clear.any(axis=3).sum(1)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'All-NaN slice encountered')
        med = np.nanmedian(wide_errors, axis=(1, 3))
        before = np.nanmedian(soft_errors, axis=(1, 3))
    states = np.array([status(n, v, a, b) for n, v, a, b in zip(count.flat, views.flat, med.flat, before.flat)])
    np.savez_compressed(dest / (hand+'_observations.npz'), times=times, sdk=sdk, soft=soft, wide=wide,
                        dots=dots, soft_px=before, wide_px=med, counts=count, views=views,
                        optical_status=states.reshape(count.shape), camera_ids=np.arange(4), work_mask=work, held_mask=held,
                        visible_views=visible_views)
