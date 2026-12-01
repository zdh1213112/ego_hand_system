"""Exercise the physical limit in the legacy solver's private case environment."""
import json
import os
from pathlib import Path
import subprocess
import sys


def test_palm_backtracking(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    pipeline = repo / 'label_export/pipeline'
    case = tmp_path / 'case.json'
    case.write_text(json.dumps(dict(id='test', recording_output=str(tmp_path),
                                    marker_placement=str(repo/'configs/glove_marker_placement.json'))))
    paths = [pipeline/'stages/legacy/solvers', pipeline, repo/'scripts', repo/'src']
    env = dict(os.environ, LABEL_PIPELINE_CASE=str(case), PYTHONPATH=os.pathsep.join(map(str, paths)))
    subprocess.run([sys.executable, __file__, str(tmp_path)], env=env, check=True)


def exercise(folder):
    import numpy as np
    import torch
    from tip_guard import backtrack_palm

    path = folder / 'candidate.npz'
    original = torch.zeros(4, 51)
    original[:, 48:] = 3.
    result = original.clone()
    result[:, 45] = torch.tensor([0.25, 1., 2., 0.8])
    before = dict(joints=np.zeros((4, 21, 3)), pass_surface=np.ones(4, dtype=bool),
                  pair_indices=np.array([100, 103, 104, 110]))
    saves = []
    def save():
        motion = result[:, 45].numpy()
        joints = before['joints'].copy()
        joints[:, 5, 0] = motion / 1000
        # The last pose loses surface contact for every nonzero motion.
        passed = np.ones(4, dtype=bool)
        passed[-1] = motion[-1] == 0
        np.savez(path, joints=joints, pass_surface=passed)
        saves.append(1)
    def excess(joints):
        return -joints[:, 5, :1]

    save()
    restored = backtrack_palm(path, before, original, result, save, excess)
    assert restored == {'103': .5, '104': .25, '110': 0.}
    np.testing.assert_array_equal(result[:, 45], [.25, .5, .5, 0.])
    np.testing.assert_array_equal(result[:, 48:], original[:, 48:])
    writes = len(saves)
    assert backtrack_palm(path, before, original, result, save, excess) == {}
    assert len(saves) == writes


if __name__ == '__main__':
    exercise(Path(sys.argv[1]))
