"""Resolve the numerical candidate separately from the byte-exact optimizations."""
DEFAULTS = dict(odd_even_windows=True, early_stopping=True, compiled_step=False,
                fast_alignment_solver=True, skip_unused_seed_exports=True)


def resolve(config, dual_hand=True):
    enabled = config.get('batched_window_fit', False)
    choices = config.get('batched_fit', {})
    if type(enabled) is not bool or not isinstance(choices, dict) or choices.keys() - DEFAULTS.keys():
        raise ValueError('Invalid batched_window_fit or batched_fit options')
    if any(type(value) is not bool for value in choices.values()):
        raise ValueError('batched_fit options must be booleans')
    flags = {key: enabled and dual_hand and choices.get(key, value) for key, value in DEFAULTS.items()}
    if flags['compiled_step']:
        raise ValueError('compiled_step has no qualified deterministic implementation')
    if enabled and not config.get('deterministic_contour', False):
        raise ValueError('batched_window_fit requires deterministic_contour')
    return dict(batched_window_fit=enabled and dual_hand, batched_fit=flags)


def environment(settings):
    return {'EGO_BATCH_'+key.upper(): str(int(value)) for key, value in settings['batched_fit'].items()}
