"""Resolve the requested MCP policy separately from its measured per-hand outcome."""

import json
from pathlib import Path


def mode(config):
    nested = config.get("parameters", {})
    value = config.get("mcp_out_mode", nested.get("mcp_out_mode", "fixed"))
    if value not in ("fixed", "auto_1dof", "coarse_3tier") or value != nested.get(
        "mcp_out_mode", value
    ):
        raise ValueError("Unknown or conflicting mcp_out_mode")
    return value


def amounts(config, defaults):
    # The automatic measurement must be blind to recording-specific historical targets.
    baseline = dict(defaults["mcp_out_mm"])
    if mode(config) == "fixed":
        historical = defaults["legacy_recording_overrides"].get(config["id"], {})
        baseline.update(historical.get("mcp_out_mm", {}))
    baseline.update(config.get("parameters", {}).get("mcp_out_mm", {}))
    baseline.update(config.get("mcp_out_mm", {}))
    return baseline


def record_decisions(settings, root):
    """Restore computed values from stage 08 for publication and checked resumes."""
    policy = settings["effective_parameters"].get("mcp_out_mode", "fixed")
    if policy == "fixed":
        return
    paths = [
        Path(root) / "review" / f"mcp_{policy}_{hand}.json"
        for hand in ("left", "right")
    ]
    decisions = {}
    for path in paths:
        result = json.loads(path.read_text())
        decisions[result["hand"]] = {
            key: result[key]
            for key in ("effective_mm", "status", "manual_review_warning", "reasons")
        }
    if set(decisions) != {"left", "right"}:
        raise ValueError("Missing a per-hand MCP decision")
    params = settings["effective_parameters"]
    params["mcp_out_mm"] = {
        hand: row["effective_mm"] for hand, row in decisions.items()
    }
    params["mcp_out_decisions"] = decisions
