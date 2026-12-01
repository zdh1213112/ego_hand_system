from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import pty
import struct
import subprocess
import sys
import termios
from threading import Event
import unicodedata

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'label_export'))
from export_progress import Status, fitting_status, main, output_status, report_activity
from export_step_progress import PHASES, step_detail


def write_record(root, step, state):
    directory = root / 'records' / step
    directory.mkdir(parents=True, exist_ok=True)
    data = dict(stage=step, state=state, started=datetime.now(timezone.utc).isoformat())
    (directory / 'run_record.json').write_text(json.dumps(data))


def test_live_status_includes_current_log_and_elapsed_time(tmp_path):
    write_record(tmp_path, 'step03', 'complete')
    write_record(tmp_path, 'step04', 'running')
    directory = tmp_path / 'native/baseline/logs'
    directory.mkdir(parents=True)
    stale = directory / 'prepare.log'
    stale.touch()
    os.utime(stale, (0, 0))
    assert fitting_status(tmp_path).log is None
    current = directory / 'fit.log'
    current.touch()
    os.utime(current, (stale.stat().st_atime, fitting_status(tmp_path).started + 1))
    status = fitting_status(tmp_path)
    assert '第 04/12 步 MANO' in status.line()
    assert '已用' in status.line()
    assert status.log == current.relative_to(tmp_path)


def test_step04_shows_current_keyframe_selection_count(tmp_path):
    write_record(tmp_path, 'step04', 'running')
    started = fitting_status(tmp_path).started
    console = tmp_path / 'records/legacy_seed/stride4/console.log'
    console.parent.mkdir(parents=True)
    console.touch()
    os.utime(console, (started + 1, started + 1))
    log = tmp_path / 'native/optimized_stride4/logs/select.log'
    log.parent.mkdir(parents=True)
    log.write_text('keyframe selection 4660 / 5608\nkeyframe selection 4700 /')
    os.utime(log, (started + 2, started + 2))
    status = fitting_status(tmp_path)
    assert '选帧 4660/5608 条轮廓（83%） · 环节 2/3' in status.line(compact=True)
    assert status.log == log.relative_to(tmp_path)

    next_log = log.with_name('calibrate.log')
    next_log.touch()
    os.utime(next_log, (started + 3, started + 3))
    status = fitting_status(tmp_path)
    assert '选帧' not in status.text and '环节 2/3' in status.text
    assert status.log == next_log.relative_to(tmp_path)


def test_quiet_work_prints_a_heartbeat_and_propagates_failure(monkeypatch):
    messages = []
    heartbeat = Event()

    def capture(line, *, file, flush):
        assert file is sys.stderr and flush
        messages.append(line)
        if len(messages) == 2:
            heartbeat.set()

    monkeypatch.setattr('export_progress.print', capture, raising=False)
    with pytest.raises(RuntimeError, match='child failed'):
        with report_activity('v4 导出', poll_seconds=.01, heartbeat_seconds=.02):
            assert heartbeat.wait(timeout=2)
            raise RuntimeError('child failed')
    assert all('v4 导出' in message for message in messages)


def test_new_subtask_prints_without_waiting_for_heartbeat(monkeypatch):
    change, shown = Event(), Event()
    def snapshot():
        return Status('fit' if change.is_set() else 'prepare')
    def capture(line, **kwargs):
        if line.endswith('fit'):
            shown.set()
    monkeypatch.setattr('export_progress.print', capture, raising=False)
    with report_activity('拟合', snapshot, poll_seconds=.01, heartbeat_seconds=30):
        change.set()
        assert shown.wait(timeout=2)


def test_last_fit_step_and_final_labels_are_distinct(tmp_path, monkeypatch, capsys):
    (tmp_path / 'settings.json').write_text('{}')
    write_record(tmp_path / 'fitting/legacy/take', 'step12', 'complete')
    monkeypatch.setattr(sys, 'argv', ['progress', str(tmp_path)])
    main()
    assert '最终 v4 标签与质量报告待确认' in capsys.readouterr().out
    (tmp_path / 'optimized/review').mkdir(parents=True)
    (tmp_path / 'optimized/review/quality_alerts.json').write_text('{}')
    (tmp_path / 'optimized/index.jsonl').touch()
    main()
    assert 'v4 标签与质量报告已写入' in capsys.readouterr().out


def test_builtin_watch_refreshes_and_exits_on_ctrl_c(tmp_path, monkeypatch, capsys):
    (tmp_path / 'settings.json').write_text('{}')
    root = tmp_path / 'fitting/legacy/take'
    write_record(root, 'step04', 'running')
    monkeypatch.setattr(sys, 'argv', ['progress', '--watch', str(tmp_path)])
    ticks = []
    def advance(seconds):
        ticks.append(seconds)
        if len(ticks) == 2:
            raise KeyboardInterrupt
        write_record(root, 'step05', 'running')
    monkeypatch.setattr('export_progress.time.sleep', advance)
    main()
    lines = capsys.readouterr().out.splitlines()
    assert ticks == [3, 3]
    assert '04/12' in lines[0] and '05/12' in lines[1]
    assert json.loads((root / 'records/step05/run_record.json').read_text())['state'] == 'running'


def test_idle_export_stops_watch_with_last_record(tmp_path, monkeypatch):
    write_record(tmp_path / 'fitting/legacy/take', 'step04', 'running')
    monkeypatch.setattr('export_progress.export_lock_held', lambda path: False)
    status, finished = output_status(tmp_path)
    assert finished and '导出已停止' in status.line()
    assert '04/12' in status.line() and '已用' not in status.line()


@pytest.fixture
def terminal():
    master, slave = pty.openpty()
    try:
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack('HHHH', 24, 50, 0, 0))
        with os.fdopen(slave, 'w', encoding='utf-8') as stream:
            yield stream, master
    finally:
        os.close(master)


def test_watch_reuses_one_terminal_row_even_with_wide_characters(terminal, monkeypatch, tmp_path):
    stream, master = terminal
    monkeypatch.setattr(sys, 'stdout', stream)
    monkeypatch.setattr(sys, 'argv', ['progress', '--watch', str(tmp_path)])
    (tmp_path / 'settings.json').write_text('{}')
    states = iter([(Status('掌指关节拟合' * 30), False), (Status('完成'), True)])
    monkeypatch.setattr('export_progress.output_status', lambda path: next(states))
    monkeypatch.setattr('export_progress.time.sleep', lambda seconds: None)
    main()
    first, final = os.read(master, 4096).decode().split('\r\033[2K')[1:]
    assert '\n' not in first
    assert sum(2 if unicodedata.east_asian_width(c) in ('F','W') else 1 for c in first) < 50
    assert final == '[导出进度] 完成\r\n'


@pytest.mark.parametrize('shared_stdout', [True, False])
def test_export_logs_do_not_overwrite_the_progress_or_other_output(terminal, monkeypatch, shared_stdout):
    stream, master = terminal
    monkeypatch.setattr(sys, 'stderr', stream)
    if shared_stdout:
        monkeypatch.setattr(sys, 'stdout', stream)
    with report_activity('拟合') as console:
        assert ('stdout' in console) == shared_stdout
        subprocess.run([sys.executable, '-c', 'import sys; print("solver warning", file=sys.stderr)'],
                       check=True, **console)
        print('parent warning', file=sys.stderr, flush=True)
        if shared_stdout:
            print('quality result', flush=True)
    # A PTY can return a short read before the final clear reaches the master.
    stream.write('\0')
    stream.flush()
    received = bytearray()
    while not received.endswith(b'\0'):
        received.extend(os.read(master, 4096))
    data = received[:-1].decode()
    assert '\r\033[2Ksolver warning\r\n' in data
    assert '\r\033[2Kparent warning\r\n' in data
    if shared_stdout:
        assert '\r\033[2Kquality result\r\n' in data
    assert data.count('\n') == (3 if shared_stdout else 2)
    assert data.endswith('\r\033[2K')


@pytest.mark.parametrize('step', range(1, 13))
def test_each_step_reports_the_current_operation(tmp_path, step):
    assert step_detail(tmp_path, step, 0, None).endswith(PHASES[step][0][0])
    for index, (name, marker) in enumerate(PHASES[step][1:], 2):
        path = tmp_path / marker.format(group=tmp_path.name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        assert f'环节 {index}/{len(PHASES[step])} {name}' in step_detail(tmp_path, step, 0, None)


def test_mcp_batches_and_subsequent_checks_do_not_share_a_percentage(tmp_path):
    log = Path('records/subprocess/runner_mcp.log')
    path = tmp_path / log
    path.parent.mkdir(parents=True)
    path.write_text('processed 108 / 246\nprocessed 124 /')
    assert step_detail(tmp_path, 8, 0, log) == '约束拟合 108/246 姿态（44%）'
    with path.open('a') as stream:
        stream.write(' 246\nprocessed 246 / 246\nchecked 246 solved 51\n')
    assert step_detail(tmp_path, 8, 0, log) == '复核指尖与关节约束'
    with path.open('a') as stream:
        stream.write('processed 3 / 49\n')
    assert '3/49' in step_detail(tmp_path, 8, 0, log)


def test_calibration_reports_only_the_current_scan(tmp_path):
    seed = tmp_path / 'native/processed/alignment/dual_alignment.json'
    seed.parent.mkdir(parents=True)
    seed.touch()
    path = tmp_path / 'records/step03/calibration_progress.json'
    path.parent.mkdir(parents=True)
    row = dict(phase=0, operation='标记点初配', done=200, total=200)
    path.write_text(json.dumps(row))
    assert '%' not in step_detail(tmp_path, 3, 0, None)
    path.write_text(json.dumps(dict(row, phase=1, operation='camera3 视频扫描', done=10)))
    assert 'camera3 视频扫描 10/200 帧（5%）' in step_detail(tmp_path, 3, 0, None)
    assert '%' not in step_detail(tmp_path, 3, path.stat().st_mtime + 1, None)


def test_label_count_uses_complete_records_from_this_step(tmp_path):
    path = tmp_path / 'index.jsonl'
    path.write_text('{"index": 28}\n{"index": 29')
    assert '已写 29 份' in step_detail(tmp_path, 10, 0, None)
    assert '已写' not in step_detail(tmp_path, 10, path.stat().st_mtime + 1, None)


def test_watcher_follows_an_active_selection_replay(tmp_path):
    write_record(tmp_path / 'fitting/legacy/take', 'step12', 'complete')
    branch = tmp_path / 'mcp_auto_select/right-1.5'
    root = branch / 'fitting/legacy/take'
    directory = root / 'records/subprocess'
    directory.mkdir(parents=True)
    (branch / 'recording.json').write_text('{}')
    (branch / 'step08.log').touch()
    (directory / 'runner_mcp.log').write_text('processed 30 / 120\n')
    status, finished = output_status(tmp_path)
    assert not finished and '补跑 08/13' in status.text and '30/120' in status.text
