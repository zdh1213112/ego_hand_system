from pathlib import Path
import json
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'label_export'))
sys.path.insert(0, str(ROOT / 'label_export/pipeline'))
from stages.raw import run_calibration
from ego_data.calibration_sampling import INSUFFICIENT_OBSERVATIONS, sampling_budgets, track_frames


def test_frame_progress_counts_completed_work_without_changing_samples(tmp_path, monkeypatch):
    path = tmp_path / 'progress.json'
    monkeypatch.setenv('EGO_CALIBRATION_PROGRESS', str(path))
    times = iter((0, 3, 3.5))
    monkeypatch.setattr('ego_data.calibration_sampling.time.monotonic', lambda: next(times))
    frames = track_frames(['a', 'b'], 2, 1, 'camera2 视频扫描')
    assert next(frames) == 'a' and json.loads(path.read_text())['done'] == 0
    assert next(frames) == 'b' and json.loads(path.read_text())['done'] == 1
    assert list(frames) == []
    assert json.loads(path.read_text()) == dict(phase=1, operation='camera2 视频扫描', done=2, total=2)


@pytest.mark.parametrize(('frames', 'budgets'), [
    (100, [180]), (359, [180]), (360, [180, 720]), (2205, [180, 720, 2205]),
])
def test_only_distinct_frame_sets_are_tried(frames, budgets):
    assert sampling_budgets(frames) == budgets


@pytest.mark.parametrize('codes', [
    [0], [INSUFFICIENT_OBSERVATIONS, 0],
    [INSUFFICIENT_OBSERVATIONS, INSUFFICIENT_OBSERVATIONS, 0],
    [INSUFFICIENT_OBSERVATIONS] * 3, [2], [1],
])
def test_retry_only_sparse_and_publish_only_last_attempt(tmp_path, monkeypatch, codes):
    attempts = []
    output = tmp_path / 'alignment'
    sync = output / 'synchronization'
    sync.mkdir(parents=True)
    (sync / 'sync.json').write_text('upstream')

    def calibrate(command):
        limit = int(command[command.index('--max-calibration-frames') + 1])
        result = Path(command[command.index('--output') + 1])
        result.mkdir()
        (result / f'attempt_{limit}').touch()
        return subprocess.CompletedProcess(command, codes[len(attempts)])

    monkeypatch.setattr(subprocess, 'run', calibrate)
    if codes[-1] == 0:
        run_calibration('align.py', tmp_path, output, 2205, attempts)
    else:
        with pytest.raises(subprocess.CalledProcessError) as error:
            run_calibration('align.py', tmp_path, output, 2205, attempts)
        assert error.value.returncode == codes[-1]
    limits = [180, 720, 2205][:len(codes)]
    assert [r['max_calibration_frames'] for r in attempts] == limits
    assert [r['exit_code'] for r in attempts] == codes
    assert [p.name for p in output.glob('attempt_*')] == (
        [] if codes[-1] == 1 else [f'attempt_{limits[-1]}']
    )
    assert (sync / 'sync.json').read_text() == 'upstream'
