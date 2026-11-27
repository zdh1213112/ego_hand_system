"""Select optical judges for the two gates that replace dynamic WiLoR."""
import os
from pathlib import Path

import numpy as np


OPTIONS = dict(wilor_gate='wilor_v2', gate_holdout_policy='none',
               optical_holdout_camera=None, holdout_in_image_alignment=True)


def resolve(config):
    policy = {key: config.get(key, value) for key, value in OPTIONS.items()}
    mode = policy['wilor_gate']
    rule = policy['gate_holdout_policy']
    camera = policy['optical_holdout_camera']
    if mode not in ('wilor_v2', 'sdk_and_optics') or rule not in ('none', 'per_frame_cycle'):
        raise ValueError(f'Invalid gate mode or holdout policy: {mode}, {rule}')
    if camera is not None or type(policy['holdout_in_image_alignment']) is not bool:
        raise ValueError('Fixed camera removal is unsupported. Use gate_holdout_policy=per_frame_cycle.')
    if (mode == 'sdk_and_optics') != (rule == 'per_frame_cycle'):
        raise ValueError('sdk_and_optics requires per_frame_cycle')
    return policy


def environment(policy, environ):
    path = str(Path(__file__).resolve().parents[1])
    paths = [p for p in environ.get('PYTHONPATH', '').split(os.pathsep) if p and p != path]
    return dict(EGO_WILOR_GATE=policy['wilor_gate'], PYTHONPATH=os.pathsep.join([path, *paths]))


def physical_gate():
    return os.environ.get('EGO_WILOR_GATE') == 'sdk_and_optics'


def partition(times, side, dots):
    """Split clear spots [time, camera, digit, marker, xy] before evaluating either fit."""
    visible = np.isfinite(dots).all(axis=-1).any(axis=-1)
    counts = visible.sum(axis=1)
    rank = (np.asarray(times, dtype=int)[:, None] + int(side)) % np.maximum(counts, 1)
    held = visible & (np.cumsum(visible, axis=1) == rank[:, None] + 1) & (counts[:, None] >= 3)
    work = visible & ~held & (counts[:, None] >= 2)
    return counts, work, held
