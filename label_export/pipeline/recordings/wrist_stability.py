"""Explicit switches for wrist recovery and reference selection."""

OPTION = "step4_robust_recovery"
GEOMETRY_GUARD = "wrist_reference_geometry_guard"
OPTIONS = (OPTION, GEOMETRY_GUARD)


def resolve(config):
    """Record the recovery switch only when the profile sets it explicitly."""
    nested = config.get("parameters", {})
    result = {}
    for key in OPTIONS:
        values = [source[key] for source in (config, nested) if key in source]
        if any(type(value) is not bool for value in values) or len(set(values)) > 1:
            raise ValueError(f"{key} must be a consistent boolean")
        if values:
            result[key] = values[0]
    return result
