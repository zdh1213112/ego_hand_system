"""Public dispatch, physical side IDs and training manifests for unified single-hand export."""
from pathlib import Path
from hashlib import sha256
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import yaml

from test_signed_label_export import paired, public_cli

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "label_export/pipeline"))
from recordings.hands import SIDES, indexed, pipeline, present


@pytest.mark.parametrize("hands", [["left"], ["right"], ["left", "right"]])
def test_public_unified_route(tmp_path, monkeypatch, hands):
    pair = paired(tmp_path, hands)
    out = tmp_path / "out"
    profile = ROOT / "configs/native_nokov_v4_unified_single.json"
    with patch("signed_label_export.subprocess.run") as launch:
        public_cli(monkeypatch, pair, out, "--optimization-config", profile)
    programs = [Path(c.args[0][2]).name for c in launch.call_args_list]
    assert programs == ["export_glove_labels.py", "export.py"]
    cfg = yaml.safe_load((out / "recording.yaml").read_text())
    settings = json.loads((out / "settings.json").read_text())
    assert json.loads((out / "recording.json").read_text()) == cfg
    for record in (cfg, settings, settings["effective_parameters"]):
        assert record["present_hands"] == hands and record["single_hand_pipeline"] == "unified_v4"
    assert cfg["native_wilor"] is None and cfg["wilor_gate"] == "sdk_and_optics"
    assert cfg["sync_mode"] == "imu_accel_optical"


def test_signed_profiles_are_unchanged():
    expected = {
        "training/configs/glove/nokov_v4_joint_lora.yaml": "42d796c6b2a784ab26e5038ec5ee946926d0513bc36bcf596292731457ad0d80",
        "training/configs/glove/nokov_v4_bbox_pinhole.yaml": "f49184eaf536c10e3f22db19eb0ae04564ba865440a6f8da34649ded168b68cf",
        "configs/native_nokov_v4.json": "79094432f3a67ed2459588832cba601035b8be77b29241be03ea2e3b40c1be51",
        "label_export/configs/native_nokov_v4.json": "79094432f3a67ed2459588832cba601035b8be77b29241be03ea2e3b40c1be51",
    }
    for filename, digest in expected.items():
        assert sha256((ROOT / filename).read_bytes()).hexdigest() == digest


def test_defaults_and_invalid_hands():
    assert present({}) == SIDES
    assert pipeline({}) == "single_hand_temporal"
    assert list(indexed(present({"present_hands":["right"]}))) == [(1,"right")]
    for invalid in ([], ["right", "left"], ["other"], ["right", "right"]):
        with pytest.raises(ValueError):
            present({"present_hands":invalid})


@pytest.mark.parametrize("hands", [("left",), ("right",), SIDES])
def test_v4_manifests_and_refinement(tmp_path, monkeypatch, hands):
    from v4 import export
    from recordings import anatomy_audit, preview

    raw, dst = tmp_path / "raw", tmp_path / "out"
    dst.mkdir()
    for folder in ("review", "images", "labels", "native/processed/ego/normalized_multiview"):
        (raw / folder).mkdir(parents=True)
    def dump(path, data):
        path.write_text(json.dumps(data))
    def write_rows(name, values):
        (raw / (name + ".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in values))
    def read_rows(name):
        return [json.loads(line) for line in (dst / (name+".jsonl")).read_text().splitlines()]
    records,frames = [],[]
    for t in (0,1):
        image = f"images/{t}.jpg"
        (raw / image).touch()
        frames.append(dict(image=image,sync_index=t))
        for s, hand in indexed(hands):
            label=f"labels/{t}_{s}.npy"
            np.save(raw / label, {"side":s})
            records.append(dict(sync_index=t,index=len(records),image=image,label=label,camera="camera0",side=s,handedness=hand))
    for name, rows in (("index",records),("train",records[:len(hands)]),("val",records[len(hands):]),("frames",frames),("rejected",[])):
        write_rows(name,rows)
    for name, data in (("summary",{"rejected_count":0}),("splits",{}),("review/dataset_targets",{})):
        dump(raw / (name+".json"),data)
    (raw/"native/processed/ego/normalized_multiview/multiview_frames.csv").write_text("sync_index\n0\n1\n")
    monkeypatch.setattr(export,"setup",lambda path:SimpleNamespace(hands=hands,indexed=indexed))
    correction = Mock(return_value=({},{}))
    monkeypatch.setattr(export,"corrections",correction)
    monkeypatch.setattr(anatomy_audit,"export_issues",lambda *args:{})
    def loaders(folder, repo):
        dump(folder/"dataset_profile.json",{"geometry_validation":{}})
        dump(folder/"loader_check.json",{})
    def video(native, review, *args, **kwargs):
        (review/'camera0_full.mp4').touch()
        return {}
    monkeypatch.setattr(export,"verify_loaders",loaders)
    monkeypatch.setattr(preview,"write_video",video)
    export.build(raw,dst,dst,{})
    assert correction.call_count == int("right" in hands)
    assert all(set(r['side'] for r in read_rows(name)) == {s for s,_ in indexed(hands)} for name in ("index","train","val"))
    assert all(f['hand_count']==len(hands) for f in read_rows("frames"))
    for r in read_rows("index"):
        assert np.load(dst/r["label"],allow_pickle=True).item()['side']==r['side']
