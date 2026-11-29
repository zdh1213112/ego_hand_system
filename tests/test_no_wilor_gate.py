import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from test_signed_label_export import REPO, paired, public_cli

PIPE = REPO/'label_export/pipeline'
sys.path[:0] = [str(PIPE),str(REPO/'label_export/joint_refit')]
from recordings import clear_spots, gate, physical_evidence
from recordings.physical_anatomy import final_optical_state, sdk_state
import csv


def test_public_export_has_no_observation_dependencies(tmp_path,monkeypatch):
    source = paired(tmp_path,['left','right'])
    profile = json.loads((REPO/'configs/native_nokov_v4_no_wilor.json').read_text())
    spec = profile['label_pipeline']
    for key in ('seed_alignment','marker_placement','single_hand_config'):
        spec[key] = str(REPO/'label_export/configs'/spec[key])
    spec['observation_weights'] = {k:str(tmp_path/'missing'/k) for k in spec['observation_weights']}
    config = tmp_path/'test.json'
    config.write_text(json.dumps(profile))
    out = tmp_path/'out'
    with patch('signed_label_export.subprocess.run') as launch:
        public_cli(monkeypatch,source,out,'--optimization-config',config)
        assert [Path(call.args[0][2]).name for call in launch.call_args_list] == ['export_glove_labels.py','export.py']
        with pytest.raises(SystemExit):
            public_cli(monkeypatch,source,out,'--optimization-config',config,'--wilor-observations',tmp_path/'nonexistent')
        assert launch.call_count==2
    actual=json.loads((out/'settings.json').read_text())['effective_parameters']
    assert gate.resolve(actual)==dict(wilor_gate='sdk_and_optics',gate_holdout_policy='per_frame_cycle', optical_holdout_camera=None,holdout_in_image_alignment=True)
    assert gate.resolve(json.loads((REPO/'configs/native_nokov_v4_legacy_wilor.json').read_text()))==gate.OPTIONS


@pytest.mark.parametrize('mode',['clear','missing','ambiguity','merged','streak','backface'])
def test_native_match_tristate(mode):
    y,x=np.indices((70,70))
    centre=np.array([[34.,34.]])
    im=np.zeros(x.shape)
    peaks=[] if mode=='missing' else ([31,37] if mode=='ambiguity' else [34])
    if mode=='merged':
        centre=np.array([[34.,34.],[38.,34.]])
    for cx in peaks:
        im+=230*np.exp(-.5*(((x-cx)/(4.2 if mode=='streak' else 1.2))**2+((y-34)/1.2)**2))
    result=clear_spots.match(im.astype(np.uint8),centre,np.full(len(centre),mode!='backface'))
    matches=int(np.isfinite(result).all(1).sum())
    state=clear_spots.status(matches*4, 2 if matches else 0,1.,1.,fast=True)
    assert state==('supported' if mode=='clear' else 'indeterminate')
    assert clear_spots.anatomy_decision('disagrees',state,4,0.)[0]==(mode=='clear')


def test_missing_sdk_and_disagreement():
    assert sdk_state(np.array([-12.,-8.,9.]),0)=='disagrees'
    assert sdk_state(np.array([-12.01,-8.,9.]),0)=='supports'
    assert sdk_state(np.array([0.,-8.,9.]),3)=='supports'
    assert sdk_state(np.array([0.,np.nan,9.]),3)=='missing'
    assert clear_spots.anatomy_decision('missing','indeterminate',3,5.)[0]
    assert not clear_spots.anatomy_decision('missing','indeterminate',3,5.001)[0]
    assert not clear_spots.anatomy_decision('disagrees','rejected',4,1.)[0]
    assert clear_spots.status(8,1,0.,1.,fast=True)=='indeterminate'
    assert clear_spots.status(4,2,1.03,1.,fast=True)=='rejected'
    assert final_optical_state('missing',2,2,2.5,1.)=='supported'
    assert final_optical_state('disagrees',2,2,2.5,1.)=='rejected'
    assert final_optical_state('disagrees',2,2,2.5,np.nan)=='indeterminate'


def test_partition_before_projection_and_audit(tmp_path):
    times = np.array([8, 11, 12, 13, 14])
    dots = np.full((5, 4, 1, 4, 2), np.nan)
    views = [[0, 2, 3], [0, 1, 2, 3], [1, 3], [2], []]
    for i, cameras in enumerate(views):
        dots[i, cameras, 0, 0] = 10
    counts, work, held = gate.partition(times, 1, dots)
    assert counts[:, 0].tolist() == [3, 4, 2, 1, 0]
    assert [np.flatnonzero(row[:, 0]).tolist() for row in held] == [[0], [0], [], [], []]
    assert [np.flatnonzero(row[:, 0]).tolist() for row in work] == [[2, 3], [1, 2, 3], [1, 3], [], []]
    before = np.linalg.norm(dots, axis=-1)
    path = tmp_path / 'held.csv'
    physical_evidence.write_holdout(path, 'observed', times, 1, [4], counts, held, before, before * 10)
    with path.open() as stream:
        records = list(csv.DictReader(stream))
    assert [(int(r['sync']), int(r['camera'])) for r in records] == [(8, 0), (11, 0)]
    assert json.loads(path.with_suffix('.json').read_text()) == dict(
        frame_digits=5, two_view_unheld_count=1, indeterminate_count=2, held_count=2)


def test_collect_reads_all_cameras(monkeypatch):
    from recordings import preview
    calls = []
    def video(path, camera):
        calls.append(camera)
        return SimpleNamespace(release=lambda: None)
    monkeypatch.setattr(preview, 'video', video)
    monkeypatch.setitem(sys.modules, 'observations', SimpleNamespace(project=lambda pts, *args: pts[..., :2],
                        read_rgb=lambda *args: np.zeros((66, 66), np.uint8)))
    transforms = [(np.eye(3), np.zeros(3))] * 4
    geo = (None, [None] * 4, transforms, {0: {f'camera{i}_frame_index': 0 for i in range(4)}})
    targets = np.ones((1, 20, 3))
    physical_evidence.collect(geo, 1, [0], targets, np.ones((1, 20), bool), targets)
    assert calls == [0, 1, 2, 3]


def test_non_gate_geometry_uses_all_cameras():
    source_paths = ['scripts/native_fourview_alignment.py', 'label_export/run_joint_refit_recording.py',
                    *('label_export/joint_refit/' + name + '.py' for name in ('contours_parallel', 'image_alignment')),
                    *('label_export/pipeline/recordings/' + name + '.py' for name in ('preview', 'wrist_select')),
                    'label_export/pipeline/v4/optics.py', 'label_export/pipeline/stages/legacy/review.py',
                    *('label_export/pipeline/stages/legacy/solvers/' + name + '.py' for name in
                      ('fit_pivot', 'lock_tips', 'observations', 'bright_spots', 'check_visible_cuff',
                       'refine_distal', 'calibrate_glove_volume'))]
    for name in source_paths:
        source = (REPO / name).read_text()
        assert all(key not in source for key in ('working_cameras', 'EGO_OPTICAL_HOLDOUT', 'physical_gate')), name


def test_validation_does_not_use_training_exclusions():
    import ast
    source = (PIPE / 'v4/export.py').read_text()
    branches = [ast.unparse(n.test) for n in ast.walk(ast.parse(source)) if isinstance(n, ast.If)
                and any(isinstance(k, ast.Name) and k.id == 'unsupported' for k in ast.walk(n.test))]
    assert 'train_sample and (time, side) in unsupported' in branches
