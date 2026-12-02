"""Resolve opt-in numerical shortcuts once, including explicit disabled flags."""
import os

SWITCHES = {
    'parallel_hands': 'PARALLEL_HANDS',
    'image_alignment': 'IMAGE_ALIGNMENT',
    'local_contours': 'LOCAL_CONTOURS',
    'skip_zero_terms': 'SKIP_ZERO_TERMS',
    'workers': 'WORKERS',
}
DEFERRED = ('window_slice', 'video_cache')


def resolve(config, *, dual_hand=True, batch=None):
    master = config.get('fast_exact_pipeline', False)
    choices = config.get('fast_exact', {})
    if type(master) is not bool or not isinstance(choices, dict):
        raise ValueError('fast_exact_pipeline requires a boolean and fast_exact an object')
    allowed = set(SWITCHES) | set(DEFERRED) | {'recording_queue', 'contour_mask_archive', 'dense_mask_inputs'}
    if set(choices) - allowed - {'worker_count'}:
        raise ValueError('Unknown fast_exact setting')
    if any(type(choices[key]) is not bool for key in choices.keys() & allowed):
        raise ValueError('Fast-exact switches require booleans')
    if any(choices.get(key) for key in DEFERRED):
        raise ValueError('A deferred fast-exact optimization was requested')
    count = choices.get('worker_count', min(4, os.cpu_count() or 1))
    if type(count) is not int or count < 1:
        raise ValueError('fast_exact.worker_count must be a positive integer')
    # Only the dual-hand step04 driver has the verified two-worker reference layout.
    if batch is None:
        from .gpu_queue import LOCK_ENV
        batch = bool(os.environ.get(LOCK_ENV))
    queued = master and batch and choices.get('recording_queue', True)
    flags = {key: master and dual_hand and choices.get(key, True) for key in SWITCHES}
    for key in ('contour_mask_archive', 'dense_mask_inputs'):
        if master and dual_hand and choices.get(key, False):
            flags[key] = True
    flags.update(dict.fromkeys(DEFERRED, False))
    flags['recording_queue'] = queued
    flags['worker_count'] = count if flags['workers'] else 2
    return dict(fast_exact_pipeline=master and (dual_hand or queued), fast_exact=flags)


def environment(settings):
    flags = settings['fast_exact']
    result = {'EGO_FAST_'+name: str(int(flags[key])) for key, name in SWITCHES.items()}
    result['EGO_FAST_CONTOUR_MASK_ARCHIVE'] = str(int(flags.get('contour_mask_archive', False)))
    result['EGO_FAST_WORKER_COUNT'] = str(flags['worker_count'])
    return result
