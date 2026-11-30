"""Explicit option for the bounded Step 4 recovery."""

OPTION = "step4_robust_recovery"
OPTIONS = (OPTION,)


def resolve(config):
    """Record the recovery switch only when the profile sets it explicitly."""
    nested = config.get("parameters", {})
    values = [source[OPTION] for source in (config, nested) if OPTION in source]
    if any(type(value) is not bool for value in values) or len(set(values)) > 1:
        raise ValueError(f"{OPTION} must be a consistent boolean")
    return {OPTION: values[0]} if values else {}
