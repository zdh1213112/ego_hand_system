"""Private seeds can be discarded only after the final hand track is published."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def test_anatomy_seeds_survive_failure_and_can_be_pruned_on_resume(tmp_path, monkeypatch):
    case = SimpleNamespace(config={'compact_fit_candidates': True}, stage=lambda name: tmp_path / name)
    interrupted = Mock(side_effect=RuntimeError("incomplete round"))
    stub = SimpleNamespace(Fit=Mock(), HANDS=('left', 'right'), WEIGHTS={'left': 1}, run=interrupted)
    monkeypatch.setitem(sys.modules, 'case_settings', case)
    monkeypatch.setitem(sys.modules, 'rounds', stub)
    path = Path(__file__).resolve().parents[1] / 'label_export/pipeline/stages/legacy/solvers/fit_wide.py'
    spec = importlib.util.spec_from_file_location('isolated_fit_wide', path)
    wide = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wide)
    folder = wide.folder('test')
    seeds = [folder / name for name in ('C', 'wide1', 'wide2')]
    for stage in seeds:
        stage.mkdir(parents=True)
        for name in ('left.npz', 'right.npz', 'left_mounts.json'):
            (stage / name).touch()
    with pytest.raises(RuntimeError, match='incomplete round'):
        wide.build('test', 'left')
    assert all((stage / 'left.npz').exists() for stage in seeds)
    final = wide.source_track('test', 'left')
    final.parent.mkdir()
    final.touch()
    wide.build('test', 'left')
    wide.build('test', 'left')
    assert final.exists()
    assert interrupted.call_count == 1
    for stage in seeds:
        assert not (stage / 'left.npz').exists()
        assert (stage / 'right.npz').exists() and (stage / 'left_mounts.json').exists()
