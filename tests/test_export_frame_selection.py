import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'label_export/pipeline'), str(ROOT/'scripts')]
from recordings.export_selection import FrameSelection, counts, dataset_poses, options, save_final_poses
from recordings.stratified_check import sample_times, validate_index


def exposure(t, c=0, s=0):
    return dict(sync_index=t, camera=f'camera{c}', side=s)


def label(x):
    joints = np.zeros((21,3), np.float32)
    joints[-1,0] = x
    return dict(joints_3d=joints, trans=np.array([0,0,1.]), K=np.eye(3),
                mano={'global_orient':np.eye(3, dtype=np.float32)[None]})


def test_motion_uses_last_kept_tracks_each_camera_and_hand_and_resets_at_real_gaps():
    sampler = FrameSelection({'mode':'motion', 'threshold_px':5})
    assert sampler.keep(101, 0, 0, label(0))
    assert not sampler.keep(102, 0, 0, label(4))
    assert sampler.keep(103, 0, 0, label(5))
    assert sampler.keep(103, 1, 0, label(5)) and sampler.keep(103, 0, 1, label(5))
    assert sampler.keep(105, 0, 0, label(5))
    stride = FrameSelection({'mode':'stride', 'stride':3})
    assert not stride.keep(101, 0, 0, {}) and stride.keep(102, 0, 0, {})
    assert options({}) == options({'export_frame_selection': {'mode':'off'}}) == {}
    for invalid in ({'mode':'stride','stride':True}, {'mode':'motion','threshold_px':float('nan')}):
        with pytest.raises(ValueError): options({'export_frame_selection':invalid})


def test_sparse_file_output_keeps_first_full_view_corrects_only_training_and_filters_unsupported(tmp_path):
    (tmp_path/'records').mkdir(); review=tmp_path/'review';review.mkdir()
    sampler=FrameSelection({'mode':'stride', 'stride':3})
    for t in (8,9,10):
        for c in (1,2):
            sampler.record(t,c,1,t,label(c),None)
    sampler.save(tmp_path)
    all_rows=sampler.exposures
    fit={'dj':np.ones((2,21,3),np.float32),'ori':np.array([np.eye(3)]*2,dtype=np.float32)}
    save_final_poses(tmp_path,review,all_rows,10,{(9,1):{}},fit,{8:(0,'rgb'),10:(1,'rgb')})
    poses,n=dataset_poses(tmp_path,1)
    assert list(poses)==[8,10] and n==4
    np.testing.assert_array_equal(poses[8], label(1)['joints_3d']+1)
    np.testing.assert_array_equal(poses[10], label(1)['joints_3d'])
    assert counts(sampler.config,all_rows,all_rows[:2])['by_hand_camera'][0]['removed']==2


def test_strata_cover_both_splits_and_use_original_gaps():
    full=[exposure(t) for t in range(100) if t not in (41,42)]
    retained=[r for r in full if r['sync_index']%2==0]
    parts={'train':retained[:33],'val':retained[33:]}
    times=sample_times(parts,full,{55})
    for rows in parts.values(): assert {r['sync_index'] for r in rows[::10]}<=times
    assert {40,44,55}<=times and 2 not in times


def test_full_structure_rejects_a_corrupt_unsampled_split_row(tmp_path):
    def dump(name,obj):
        (tmp_path/name).write_text(json.dumps(obj))
    def lines(name,rs):
        (tmp_path/name).write_text(''.join(json.dumps(r)+'\n' for r in rs))
    rows=[dict(exposure(i),index=i,source_group='g',image=f'i{i}',label=f'l{i}') for i in range(3)]
    lines('index.jsonl',rows);lines('train.jsonl', rows[:2]);lines('val.jsonl',rows[2:])
    lines('frames.jsonl',[dict(r,hand_count=1,hands=[r]) for r in rows])
    dump('splits.json', {'source_positions':{'train':[0,1],'val':[2]},'val_starts_at':{'g':2}})
    assert validate_index(tmp_path)[0]==rows
    lines('train.jsonl',[rows[0],dict(rows[1],label='corrupt')])
    with pytest.raises(ValueError,match='source positions'):validate_index(tmp_path)


def test_gap_crossing_split_selects_nearest_retained_samples_on_both_sides():
    source = [exposure(t) for t in (1, 2, 3, 4, 9, 10, 11, 12, 13)]
    parts = {'train': [exposure(t) for t in (1, 3)], 'val': [exposure(t) for t in (10, 13)]}
    assert sample_times(parts, source, set()) == {1, 3, 10}
    report = counts({'mode': 'stride'}, source, parts['train'], hands=('left',))
    assert len(report['by_hand_camera']) == 4
    assert report['by_hand_camera'][-1] == dict(hand='left', camera='camera3', retained=0, removed=0)


@pytest.mark.parametrize('overrides', [
    {'export_frame_selection': {'mode': 'off'}, 'step12_stratified_check': False},
    {'export_frame_selection': {'mode': 'motion'}},
    {'parallel_hand_camera_fit': True},
    {'parallel_hand_camera_fit': False},
    {'compact_fit_candidates': False},
    {'compact_fit_candidates': True, 'parallel_hand_camera_fit': True},
    {'step12_stratified_check': True},
])
def test_export_options_reach_the_public_recording_and_resume_settings(tmp_path, monkeypatch, overrides):
    from unittest.mock import patch
    import yaml
    from test_signed_label_export import LEGACY_PROFILE, paired, public_cli

    profile_path = LEGACY_PROFILE.resolve()
    profile = json.loads(profile_path.read_text())
    for name in ('seed_alignment', 'marker_placement', 'single_hand_config'):
        profile['label_pipeline'][name] = str(profile_path.parent / profile['label_pipeline'][name])
    profile['label_pipeline']['observation_weights'] = dict.fromkeys(
        profile['label_pipeline']['observation_weights'], str(tmp_path / 'observations.npz')
    )
    profile.update(overrides)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(profile))
    observations = tmp_path / 'observations.npz'
    observations.touch()
    out = tmp_path / 'run'
    with patch('signed_label_export.subprocess.run'):
        public_cli(monkeypatch, paired(tmp_path, ['left', 'right']), out, '--optimization-config', path,
                   '--wilor-observations', observations)
    recording = yaml.safe_load((out / 'recording.yaml').read_text())
    settings = json.loads((out / 'settings.json').read_text())
    for cfg in (recording, settings, settings['effective_parameters']):
        assert {k: cfg[k] for k in ('export_frame_selection', 'step12_stratified_check') if k in cfg} == options(overrides)
        for name in ('parallel_hand_camera_fit', 'compact_fit_candidates'):
            if overrides.get(name):
                assert cfg[name] is True
            else:
                assert name not in cfg
