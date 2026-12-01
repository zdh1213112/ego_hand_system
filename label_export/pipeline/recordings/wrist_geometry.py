"""Check a proposed wrist anchor in the native camera-0 fisheye geometry."""
import json
import numpy as np
from scipy.optimize import brentq

MAX_ANGLE_DEG = 75.
MAX_SHIFT_MM = 40.
ROOT_BOUND_M = .05


def complete_rotations(template, points):
    centered = template - template.mean(0)
    u, singular, vt = np.linalg.svd(centered.T @ (points - points.mean(1, keepdims=True)))
    if np.any(singular[:, 1] < 1e-6):
        raise ValueError("A three-point set does not define a wrist plane")
    flip = np.tile(np.eye(3), (len(points), 1, 1))
    flip[:, 2, 2] = np.linalg.det(u @ vt)
    return (u @ flip @ vt).transpose(0, 2, 1)


def cuff_template(initial, complete):
    center = initial.mean(0)
    template = initial.copy()
    for _ in range(4):
        rotation = complete_rotations(template, complete)
        template = np.median((complete - complete.mean(1, keepdims=True)) @ rotation, axis=0)
        template += center - template.mean(0)
    return template


def projection_check(position, origin, project_x):
    if not np.isfinite([position, origin]).all():
        raise ValueError("Nonfinite cuff or wrist position")
    angle = float(np.degrees(np.arctan2(np.linalg.norm(position[:2]), position[2])))
    depth = float(position[2] * 1000)
    shift = None
    reasons = []
    if angle > MAX_ANGLE_DEG:
        reasons.append("off_axis")
    if min(position[2], origin[2]) <= 0:
        reasons.append("behind_camera")
    else:
        target = project_x(origin)
        def residual(delta):
            return project_x(position + [delta, 0., 0.]) - target
        limits = [residual(-ROOT_BOUND_M), residual(ROOT_BOUND_M)]
        if not np.isfinite(limits).all():
            raise ValueError("Nonfinite wrist projection")
        if limits[0] * limits[1] > 0:
            reasons.append("no_bracket")
        else:
            shift = float(1000 * brentq(residual, -ROOT_BOUND_M, ROOT_BOUND_M))
            if abs(shift) >= MAX_SHIFT_MM:
                reasons.append("near_root_bound")
    return dict(angle_deg=angle, depth_mm=depth, shift_mm=shift, reasons=reasons)


def check_anchor(sync, times, wrists, cuffs, initial, shape_sync, project_x):
    # Step 07 estimates its template outside the validation split, and its pivot
    # from complete cuffs in block zero. Use the same sets for each trial anchor.
    held = (times // 120 % 4 == 2) & (abs(times - sync) > 120)
    for t in shape_sync:
        held &= abs(times - t) > 8
    template = cuff_template(initial, cuffs[~held])
    rotation = complete_rotations(template, cuffs)
    origins = cuffs.mean(1) - rotation @ template.mean(0)
    use = (times // 120 % 4 == 0) & (abs(times - sync) > 120)
    if use.sum() < 20:
        raise ValueError("Insufficient complete cuff observations for pivot calibration")
    local = np.einsum('nji,nj->ni', rotation[use], wrists[use] - origins[use])
    i = np.flatnonzero(times == sync).item()
    position = origins[i] + rotation[i] @ np.median(local, axis=0)
    return dict(sync=sync, **projection_check(position, origins[i], project_x))


def select_reference(first, ordered, check):
    trials = []
    for candidate in [first, *(c for c in ordered if c['sync'] != first['sync'])]:
        trial = check(candidate['sync'])
        trials.append(trial)
        if not trial['reasons']:
            if len(trials) == 1:
                return first, None
            chosen, action = candidate, 'reselected'
            break
    else:
        chosen, action = first, 'zero_shift'
    return chosen, dict(action=action, original_sync=first['sync'], selected_sync=chosen['sync'],
                        max_angle_deg=MAX_ANGLE_DEG, max_abs_shift_mm=MAX_SHIFT_MM,
                        root_bound_mm=ROOT_BOUND_M * 1000, trials=trials)


def reference_events(root):
    selection=json.loads((root/'review/adaptive_wrist/selection.json').read_text())
    return {hand: row['wrist_reference_geometry'] for hand,row in selection['hands'].items()
            if 'wrist_reference_geometry' in row}
