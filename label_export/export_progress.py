"""Report progress from the v4 exporter's existing step records and solver logs."""
import argparse
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from threading import Event, Lock, Thread
import time
import unicodedata

from export_step_progress import step_detail


STEPS = (
    '原始数据转换', '视频与动捕同步', '多相机空间标定', 'MANO 与手套轮廓拟合',
    '时序拟合', '指尖与腕部参照标定', '腕带与手指解剖拟合', '掌指关节拟合',
    '整理姿态序列', '逐曝光生成标签', '组装数据集并划分样本', '验证读取并生成复核材料',
)
STATES = {'running': '进行中', 'complete': '已完成', 'failed': '失败',
          'awaiting_wrist_signoff': '等待腕部签收'}


@dataclass(frozen=True)
class Status:
    text: str
    started: float | None = None
    log: Path | None = None

    def line(self, *, compact=False):
        parts = [f'[导出进度] {self.text}']
        if self.started is not None:
            minutes, seconds = divmod(max(0, int(time.time() - self.started)), 60)
            parts.append(f'已用 {minutes}分{seconds:02}秒')
        if self.log is not None:
            parts.append(self.log.name if compact else f'最近日志 {self.log}')
        return ' · '.join(parts)


class ProgressLine:
    def __init__(self, stream):
        self.stream = stream
        self.inline = stream.isatty()
        self.text = ''
        self.lock = Lock()

    def _draw(self):
        # Leave the last cell free so a wide character cannot wrap onto another row.
        try:
            columns = os.get_terminal_size(self.stream.fileno()).columns or 80
        except OSError:
            columns = 80
        available = columns - 1
        end = 0
        for char in self.text:
            width = 2 if unicodedata.east_asian_width(char) in ('W', 'F', 'A') else 1
            if unicodedata.combining(char):
                width = 0
            if width > available:
                break
            available -= width
            end += 1
        self.stream.write('\r\033[2K' + self.text[:end])

    def update(self, status):
        with self.lock:
            self.text = status.line(compact=self.inline)
            if self.inline:
                self._draw()
                self.stream.flush()
            else:
                print(self.text, file=self.stream, flush=True)

    def finish(self, *, keep):
        if self.inline and self.text:
            self.stream.write('\n' if keep else '\r\033[2K')
            self.stream.flush()
            self.text = ''

    @contextmanager
    def child_output(self):
        """Serialize ordinary terminal logs with redraws. Leave redirected stdout alone."""
        if not self.inline:
            yield {}
            return

        shared_tty = sys.stdout.isatty() and os.path.samestat(
            os.fstat(sys.stdout.fileno()), os.fstat(self.stream.fileno()))
        reader, writer = os.pipe()
        encoding = self.stream.encoding or 'utf-8'

        def relay():
            with os.fdopen(reader, 'r', encoding=encoding, errors='replace') as source:
                for line in source:
                    with self.lock:
                        self.stream.write('\r\033[2K' + line)
                        if not line.endswith('\n'):
                            self.stream.write('\n')
                        self._draw()
                        self.stream.flush()

        worker = Thread(target=relay, daemon=True)
        worker.start()
        try:
            with os.fdopen(writer, 'w', buffering=1, encoding=encoding) as sink:
                options = {'stderr': sink}
                if shared_tty:
                    options['stdout'] = sink
                stdout_context = redirect_stdout(sink) if shared_tty else nullcontext()
                with redirect_stderr(sink), stdout_context:
                    yield options
        finally:
            worker.join()


def latest_log(root, step, started):
    folders = ['records/subprocess', 'records/legacy_solver']
    if step == 4:
        folders.extend(['native/baseline/logs', 'native/optimized_stride4/logs'])
    latest = None
    for folder in folders:
        for path in (root / folder).glob('*.log'):
            try:
                modified = path.stat().st_mtime
            except FileNotFoundError:
                continue
            if modified >= started:
                started, latest = modified, path.relative_to(root)
    return latest


def fitting_status(root, *, output=None):
    records = sorted((root / 'records').glob('step[0-9][0-9]/run_record.json'))
    if not records:
        return None
    row = json.loads(records[-1].read_text())
    step = int(row['stage'][4:])
    if not 1 <= step <= len(STEPS):
        raise ValueError(f'未知的拟合步骤 {step}')
    state = row['state']
    text = f'第 {step:02}/12 步 {STEPS[step - 1]} · {STATES.get(state, state)}'
    if state == 'running':
        started = datetime.fromisoformat(row['started']).timestamp()
        log = latest_log(root, step, started)
        detail = step_detail(root, step, started, log)
        return Status(f'第 {step:02}/12 步 {STEPS[step - 1]} · {detail}', started, log)
    if step == len(STEPS) and state == 'complete':
        if output is not None:
            progress = postfit_status(output)
            if progress:
                return progress
        return Status(text + ' · 最终 v4 标签与质量报告待确认')
    if state == 'failed':
        if reason := row.get('failure'):
            text += ' · ' + ' '.join(reason.split())
        return Status(text, log=records[-1].relative_to(root))
    return Status(text)


def postfit_status(output):
    """Read the v4 build or optional MCP replay after the twelve fitting steps."""
    ranking = output / 'mcp_auto_select'
    replay_logs = list(ranking.glob('*/step[0-9][0-9].log'))
    if replay_logs:
        path = max(replay_logs, key=lambda item: item.stat().st_mtime_ns)
        step = int(path.stem[4:])
        receipt = path.with_suffix('.json')
        label = f'MCP 选档 {path.parent.name}'
        if receipt.is_file():
            try:
                code = json.loads(receipt.read_text())['exit']
            except (ValueError, KeyError):
                return Status(label)
            return Status(f'{label} · 补跑步骤 {step:02} ' + ('完成' if code == 0 else '失败'))
        if 8 <= step <= 12:
            roots = list((path.parent / 'fitting/legacy').glob('*/records'))
            if len(roots) == 1:
                root = roots[0].parent
                # Replay logs can be appended to while the child runs. The previous
                # receipt (or the branch config for Step 08) predates the current step.
                previous = path.parent / ('recording.json' if step == 8 else f'step{step-1:02}.json')
                since = previous.stat().st_mtime if previous.exists() else path.stat().st_mtime
                log = latest_log(root, step, since)
                detail = step_detail(root, step, since, log)
                return Status(f'{label} · 补跑 {step:02}/13 · {detail}')
        return Status(f'{label} · 补跑 {step:02}/13')
    base = ranking / 'default' if ranking.is_dir() else output
    if (base / 'optimized/review/quality_alerts.json').is_file():
        return Status('MCP 自动选档与质量复核')
    for staging in base.glob('.v4-*'):
        if staging.is_dir():
            for path, label in [('export_sha256.csv', '校验文件摘要'), ('review/camera0_full.mp4', '渲染复核视频'),
                                ('geometry_check.log', '验证训练读取'), ('index.jsonl', '划分样本')]:
                if (staging / path).is_file():
                    return Status(f'最终 v4 标签 · {label}')
            return Status('最终 v4 标签 · 整理样本')
    return None


@contextmanager
def report_activity(label, read_status=None, *, poll_seconds=2, heartbeat_seconds=30):
    """Write changes and periodic updates to stderr while the caller does the work."""
    start = time.time()
    fallback = Status(label, start)
    stop = Event()

    def snapshot():
        try:
            return (read_status() or fallback) if read_status else fallback
        except (OSError, ValueError, TypeError, KeyError):
            return fallback

    first = snapshot()
    display = ProgressLine(sys.stderr)
    display.update(first)

    def report():
        previous, last_print = first, time.monotonic()
        while not stop.wait(poll_seconds):
            current = snapshot()
            now = time.monotonic()
            if display.inline or current != previous or now - last_print >= heartbeat_seconds:
                display.update(current)
                previous, last_print = current, now

    thread = Thread(target=report, daemon=True)
    thread.start()
    try:
        with display.child_output() as options:
            yield options
    finally:
        stop.set()
        thread.join()
        display.finish(keep=False)


def export_lock_held(output):
    """Observe the Linux export lock without acquiring it or disturbing a resume."""
    try:
        info = (output / '.export.lock').stat()
        locks = Path('/proc/locks').read_text().splitlines()
    except OSError:
        return None
    key = f'{os.major(info.st_dev):02x}:{os.minor(info.st_dev):02x}:{info.st_ino}'
    return any(line.split()[1:4] == ['FLOCK', 'ADVISORY', 'WRITE'] and key in line.split()
               for line in locks)


def output_status(output):
    if (output / 'optimized/review/quality_alerts.json').is_file() and (output / 'optimized/index.jsonl').is_file():
        return Status('v4 标签与质量报告已写入'), True
    roots = list((output / 'fitting/legacy').glob('*/records'))
    if len(roots) > 1:
        raise ValueError('输出目录中包含多个录制')
    status = fitting_status(roots[0].parent, output=output) if roots else None
    status = status or Status('尚无拟合步骤记录')
    if export_lock_held(output) is False:
        return Status('导出已停止。最近记录为 ' + status.text, log=status.log), True
    return status, False


def main():
    parser = argparse.ArgumentParser(description='查看一次 v4 标签导出的最新运行记录')
    parser.add_argument('output', type=Path, help='导出命令的 --output 目录')
    parser.add_argument('--watch', action='store_true', help='每 3 秒刷新，按 Ctrl+C 退出查看')
    args = parser.parse_args()
    if not (args.output / 'settings.json').is_file():
        parser.error(f'找不到导出记录 {args.output}')
    display = ProgressLine(sys.stdout)
    try:
        while True:
            status, finished = output_status(args.output)
            if not args.watch or finished:
                display.finish(keep=False)
                print(status.line(), flush=True)
                return
            display.update(status)
            time.sleep(3)
    except KeyboardInterrupt:
        return
    except (OSError, ValueError) as error:
        display.finish(keep=False)
        parser.error(str(error))
    finally:
        display.finish(keep=True)


if __name__ == '__main__':
    main()
