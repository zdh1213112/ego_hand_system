import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'label_export/pipeline'))
from recordings.dense_observations import reuse_reference, source_for_solver, validate_output


def write_input(directory, hand, root):
    points = np.ones((len(root), 3), dtype=np.float32)
    path = directory / f'{hand}_pilot.npz'
    np.savez(path, pair_indices=np.arange(len(root)) + 1079, finger0_target=root,
             joints=points[:, None], vertices=points[:, None], hand_pose_pca=points,
             global_orient=points, translation=points, wrist_local=np.arange(3))
    return path


def test_local_gap_keeps_other_hand_and_sync_numbers(tmp_path):
    source = tmp_path / 'aligned'
    source.mkdir()
    root = np.ones((3, 3))
    right = write_input(source, 'right', root)
    root[1] = np.nan
    write_input(source, 'left', root)
    directory = source_for_solver(source, tmp_path / 'reference')
    assert (directory / right.name).samefile(right)
    with np.load(directory / 'left_pilot.npz') as data:
        np.testing.assert_array_equal(data['pair_indices'], [1079, 1081])
        np.testing.assert_array_equal(data['wrist_local'], [0, 1, 2])
    report = json.loads((directory / 'measured_root.json').read_text())
    assert report['left_pilot.npz']['by_field']['finger0_target'] == [1080]
    assert report['right_pilot.npz']['excluded_sync'] == []


def test_all_roots_missing_identifies_the_hand(tmp_path):
    write_input(tmp_path, 'left', np.ones((3, 3)))
    write_input(tmp_path, 'right', np.full((3, 3), np.nan))
    with pytest.raises(ValueError, match='right_pilot.*no valid initial poses'):
        source_for_solver(tmp_path, tmp_path / 'reference')


@pytest.mark.parametrize('damage', ['nan', 'missing_hand', 'truncated'])
def test_reference_cache_checks_observed_results_before_reuse(tmp_path, damage):
    reference = tmp_path / 'reference'
    final = reference / 'final'
    final.mkdir(parents=True)
    hands = ('left', 'right')
    (reference / 'summary.json').write_text(json.dumps({'hands': {h: {'kept': 1} for h in hands}}))
    fields = {key: np.ones((1, 3)) for key in
              ('joints', 'vertices', 'translation', 'global_orient', 'hand_pose_pca', 'predicted24')}
    fields.update(pair_indices=[1079], root_anchor_error_mm=[1.], marker_valid=[[True, False]],
                  marker_error_mm=[[0., np.nan]], target24_uncorrected=[[np.nan]])
    for h in hands:
        np.savez(final / f'{h}_pilot.npz', **fields)
    for child in ('bounded', 'contour'):
        (tmp_path / child).mkdir()
    assert reuse_reference(tmp_path, hands)
    path = final / 'right_pilot.npz'
    if damage == 'nan':
        fields['joints'][0, 0] = np.nan
        np.savez(path, **fields)
        with pytest.raises(ValueError, match='nonfinite joints at sync .*1079'):
            validate_output(reference, hands)
    elif damage == 'missing_hand':
        path.unlink()
    else:
        path.write_bytes(path.read_bytes()[:100])
    assert not reuse_reference(tmp_path, hands)
    assert reference.exists()
    for child in ('bounded', 'contour'):
        assert not (tmp_path / child).exists()
        assert len(list(tmp_path.glob(child + '.incomplete.*'))) == 1
