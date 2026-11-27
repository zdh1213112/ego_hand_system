from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'label_export/pipeline'))
sys.path.insert(0, str(ROOT/'label_export'))
from determinism import gpu_queue
from queue_recordings import inputs


def test_queued_public_export_preserves_original_stage_order(tmp_path, monkeypatch):
    from test_signed_label_export import paired, public_cli
    recording = paired(tmp_path, ['left', 'right'])
    obs, out = tmp_path/'observations.npz', tmp_path/'labels'
    obs.touch()
    monkeypatch.setenv(gpu_queue.LOCK_ENV, str(tmp_path/'gpu.lock'))
    with patch('signed_label_export.subprocess.run') as launch:
        public_cli(monkeypatch, recording, out, '--wilor-observations', obs,
                   '--optimization-config', ROOT/'configs/native_nokov_v4_det_fast.json')
    cpu, fit, export = launch.call_args_list
    assert Path(cpu.args[0][2]) == ROOT/'label_export/pipeline/stages/convert.py'
    assert Path(cpu.args[0][-1]) == out/'fitting/legacy'/recording.name/'converted'
    assert Path(fit.args[0][2]) == ROOT/'label_export/pipeline/export_glove_labels.py'
    assert '--from' not in fit.args[0] and '--to' not in fit.args[0]
    assert 'pass_fds' not in cpu.kwargs
    assert len(fit.kwargs['pass_fds']) == len(export.kwargs['pass_fds']) == 1
    assert Path(export.args[0][2]) == ROOT/'label_export/pipeline/v4/export.py'
    assert json.loads((out/'settings.json').read_text())['fast_exact']['recording_queue']
    monkeypatch.delenv(gpu_queue.LOCK_ENV)
    monkeypatch.setenv('XDG_RUNTIME_DIR', str(tmp_path))
    with patch('signed_label_export.subprocess.run') as resumed:
        public_cli(monkeypatch, recording, out, '--wilor-observations', obs, '--resume',
                   '--optimization-config', ROOT/'configs/native_nokov_v4_det_fast.json')
    assert resumed.call_args_list[-1].kwargs['env'][gpu_queue.LOCK_ENV] == str(tmp_path/'gpu.lock')


def test_gpu_lease_serializes_independent_child_processes(tmp_path):
    script = """import json, os, sys, time
from pathlib import Path
target = Path(sys.argv[1])
start = time.monotonic_ns()
fd = os.open(target.parent/'on_gpu', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
time.sleep(.15)
os.close(fd)
(target.parent/'on_gpu').unlink()
target.write_text(json.dumps([start, time.monotonic_ns()]))
"""
    def task(i):
        f = tmp_path/f'{i}.json'
        gpu_queue.run([sys.executable,'-c',script,str(f)],lock_path=tmp_path/'gpu.lock',check=True)
        return json.loads(f.read_text())
    with ThreadPoolExecutor(max_workers=2) as pool:
        intervals = sorted(pool.map(task, range(2)))
    assert intervals[0][1] <= intervals[1][0]


def test_queue_rejects_overlapping_outputs_before_launch(tmp_path):
    recording = tmp_path/'in'
    recording.mkdir()
    manifest = tmp_path/'jobs.json'
    manifest.write_text(json.dumps([{'recording':'in','output':'out'}, {'recording':'in','output':'out/sub'}]))
    with pytest.raises(ValueError, match='overlap'):
        inputs(manifest, ROOT/'configs/native_nokov_v4_det_fast.json', False)
