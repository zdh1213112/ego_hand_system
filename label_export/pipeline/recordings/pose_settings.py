"""Resolve the Gaussian pose prior for the dual-hand anatomical solver."""
import json
import math


def resolve(config, parameters):
    nested = config.get("parameters", {})
    kind = config.get("pose_prior", nested.get("pose_prior", parameters["pose_prior"]))
    if nested.get("pose_prior", kind) != kind:
        raise ValueError("Conflicting pose_prior settings")
    if kind not in ("wilor_pose2906", "mano_pca"):
        raise ValueError("Unknown pose_prior")

    defaults = parameters["prior_weight"]
    override = {}
    for scope in (nested, config):
        if "prior_weight" not in scope:
            continue
        weights = scope["prior_weight"]
        if not isinstance(weights, dict) or not weights or weights.keys() - defaults.keys():
            raise ValueError("prior_weight accepts left and right weights")
        for side, value in weights.items():
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("prior_weight must be finite and nonnegative")
            if side in override and override[side] != value:
                raise ValueError("Conflicting prior_weight settings")
            override[side] = value
    return {"pose_prior": kind, "prior_weight": {**defaults, **override}}


def environment(settings):
    return {"EGO_POSE_PRIOR": settings["pose_prior"],
            "EGO_PRIOR_WEIGHT": json.dumps(settings["prior_weight"], sort_keys=True)}
