"""Alarm-triggered recording-wide MCP tier selection under the frozen physical rule."""
from hashlib import sha256
import json
from pathlib import Path

from stages.signed import write_json

OPTION = "mcp_auto_select_on_alert"
RULE = Path(__file__).resolve().parents[1] / "assets/mcp_auto_select_rule.json"
HANDS = ("left", "right")


def enabled(config, default=False):
    nested = config.get("parameters", {})
    value = config.get(OPTION, nested.get(OPTION, default))
    if type(value) is not bool or nested.get(OPTION, value) != value:
        raise ValueError(f"Invalid or conflicting {OPTION}")
    return value


def read(path):
    return json.loads(path.read_text())


def default_amounts():
    trigger = read(RULE)["trigger"]
    return {hand: trigger[f"{hand}_default_mm"] for hand in HANDS}


def assess(default, candidate, policy):
    def delta(key):
        a, b = candidate[key], default[key]
        return a-b if a is not None and b is not None else None

    hyper, zig = delta("mean_hyper_pp"), delta("mean_zig_pp")
    hard = dict(passed_19=candidate["passed_19"] >= default["passed_19"],
                hyper=hyper is not None and hyper <= policy["max_mean_hyper_delta_pp"],
                zig=zig is not None and zig <= policy["max_mean_zig_delta_pp"])
    return dict(candidate, delta_hyper_mean_pp=hyper, delta_zig_mean_pp=zig, hard=hard)


def rank(variants, default, tie):
    valid = [amount for amount, row in variants.items() if all(row["hard"].values()) and row["score"] is not None]
    if not valid:
        return default, False
    minimum = min(variants[amount]["score"]["score"] for amount in valid)

    def preference(amount):
        row = variants[amount]
        return (-row["surface_pass_ratio"], -row["export_coverage_ratio"], abs(amount-default), -amount)

    tied = [amount for amount in valid if variants[amount]["score"]["score"] - minimum <= tie]
    return min(tied, key=preference), any(amount != default for amount in valid)


def coordinate(recording, hands, base, audit_dir, replay, evidence=None):
    """Call real stage replays or verified replay artifacts using the same decision path."""
    if evidence is None:
        from recordings import mcp_auto_evidence as evidence

    rule_bytes = RULE.read_bytes()
    spec = json.loads(rule_bytes)
    default = {hand: spec["trigger"][f"{hand}_default_mm"] for hand in hands}
    quality = read(base.dataset / "review/quality_alerts.json")
    candidates = {tuple(default.items()): base}
    decisions = {}
    proof = dict(schema=1, rule_sha256=sha256(rule_bytes).hexdigest(), recording=recording,
                 hands=decisions, default_mm=default, replay_count=0, replays=[])
    audit_dir.mkdir(parents=True, exist_ok=True)

    def trial(amounts):
        key = tuple(amounts.items())
        if key not in candidates:
            candidates[key] = replay(amounts)
            proof["replays"].append(dict(amounts_mm=amounts, dataset=str(candidates[key].dataset)))
            proof["replay_count"] += 1
        return candidates[key]

    chosen = dict(default)
    for hand, amount in default.items():
        side = HANDS.index(hand)
        triggers = [a for a in quality["alerts"] if a["hand"] == hand]
        result = decisions[hand] = dict(default_mm=amount, initial_mm=amount, final_mm=amount,
                                        trigger_alerts=triggers, triggered=bool(triggers),
                                        score_cohort={"leaked_held_spots": 0}, variants={},
                                        reasons=[], holdout={"status": "no_trigger"})
        if not triggers:
            continue
        arms = {amount: base}
        for other in spec["candidate_mcp_out_mm"]:
            if other != amount:
                arms[other] = trial({**default, hand: other})
        summaries = {mm: evidence.anatomy(arm, side) for mm, arm in arms.items()}
        scores, cohort = evidence.working(recording, side, base.root, arms, spec["score"])
        # Without the default counterpart there can be no comparison on a common cohort.
        if amount not in scores:
            scores = {}
        variants = {mm: dict(assess(summaries[amount], row, spec["eligibility"]), score=scores.get(mm))
                    for mm, row in summaries.items()}
        initial, has_alternative = rank(variants, amount, spec["score"]["tie_within_minimum"])
        result.update(initial_mm=initial, variants=variants, score_cohort=cohort,
                      holdout={"status": "same_as_default"} if initial == amount else {"status": "pending"})
        if not has_alternative:
            result["reasons"].append("no_usable_non_default_candidate")
        write_json(audit_dir / f"{hand}_provisional.json", proof)
        if initial != amount:
            post = evidence.holdout(recording, side, base, arms[initial], spec["post_selection_holdout"])
            result["holdout"] = post
            if post["safe"]:
                result["final_mm"] = chosen[hand] = initial
            else:
                result["reasons"].append("independent_holdout_failed")

    # Independent decisions can be delivered together only from an actual combined export.
    combined = tuple(chosen.items()) not in candidates
    final = trial(chosen)
    if combined:
        failed = False
        for hand, mm in chosen.items():
            if mm == default[hand]:
                continue
            side = HANDS.index(hand)
            decision = decisions[hand]
            hard = assess(decision["variants"][default[hand]], evidence.anatomy(final, side), spec["eligibility"])
            post = evidence.holdout(recording, side, base, final, spec["post_selection_holdout"])
            decision["combined_export"] = dict(anatomy=hard, holdout=post)
            failed |= not (all(hard["hard"].values()) and post["safe"])
        if failed:
            final, chosen = base, dict(default)
            for hand, decision in decisions.items():
                if decision["final_mm"] != default[hand]:
                    decision["reasons"].append("combined_export_failed_independent_checks")
                    decision["final_mm"] = default[hand]

    alerts = read(final.dataset / "review/quality_alerts.json")
    reasons = [f"{hand}:{reason}" for hand, decision in decisions.items() for reason in decision["reasons"]]
    if alerts["manual_review_warning"]:
        reasons.append("final_quality_alerts")
    proof.update(final_mm=chosen, selected_dataset=str(final.dataset), selected_source=str(final.root),
                 final_alerts=alerts["alerts"], manual_review_warning=bool(reasons), manual_review_reasons=reasons)
    return final, proof


def install(final, proof, output):
    """Bind the public path to the reviewed branch without modifying other candidates."""
    public = output / "optimized"
    if public.exists() or public.is_symlink():
        if not public.is_symlink() or public.resolve() != final.dataset.resolve():
            raise ValueError(f"Different dataset is already delivered at {public}")
    # Keep the public symlink relative and reproducible within this export directory.
    target = final.dataset.resolve(strict=True)
    relative = target.relative_to(output.resolve())
    write_json(target / "review/mcp_auto_select.json", proof)
    if not public.is_symlink():
        public.symlink_to(relative, target_is_directory=True)
    return public
