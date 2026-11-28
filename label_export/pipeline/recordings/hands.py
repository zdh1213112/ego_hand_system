"""Physical side slots are stable even when only the right hand was recorded."""
import json

SIDES = ("left", "right")


def present(config):
    hands = tuple(config.get("present_hands", SIDES))
    if not hands or hands != tuple(hand for hand in SIDES if hand in hands):
        raise ValueError("present_hands must contain recorded physical sides in left/right order")
    return hands


def indexed(hands):
    return ((SIDES.index(hand), hand) for hand in hands)


def from_root(root):
    path = root / "records/raw_case.json"
    return present(json.loads(path.read_text())) if path.is_file() else SIDES


def pipeline(config):
    params = config.get("parameters", config.get("label_pipeline", {}).get("overrides", {}).get("parameters", {}))
    name = config.get("single_hand_pipeline", params.get("single_hand_pipeline", "single_hand_temporal"))
    if name not in ("single_hand_temporal", "unified_v4") or name != params.get("single_hand_pipeline", name):
        raise ValueError("Unknown or conflicting single_hand_pipeline")
    return name
