"""Frame selection and the insufficient-observations exit status for spatial calibration."""
from contextlib import closing
import json
import os
from pathlib import Path
import time

from .dataset import SequentialVideoReader


INSUFFICIENT_OBSERVATIONS = 3


def track_frames(items, total, phase, operation):
    """Publish scan counts for a live export, at most once per two seconds."""
    target = os.environ.get('EGO_CALIBRATION_PROGRESS')
    if not target:
        yield from items
        return
    path = Path(target)
    temporary = path.with_suffix('.tmp')
    def report(done):
        row = dict(phase=phase, operation=operation, done=done, total=total)
        try:
            temporary.write_text(json.dumps(row, ensure_ascii=False))
            temporary.replace(path)
        except OSError:
            # Telemetry is optional and never participates in calibration acceptance.
            pass
    report(0)
    last = time.monotonic()
    for done, item in enumerate(items, 1):
        yield item
        now = time.monotonic()
        if done == total or now - last >= 2:
            report(done)
            last = now


def sampling_budgets(frame_count):
    """Keep the original stride first, then try denser, distinct sets of frames."""
    if frame_count < 1:
        raise ValueError("No synchronized frames available for calibration")
    budgets = []
    previous_stride = None
    for limit in (180, 720, frame_count):
        stride = max(1, frame_count // limit)
        if stride != previous_stride:
            budgets.append(limit)
            previous_stride = stride
        if stride == 1:
            break
    return budgets


def stream_camera0(dataset, rows, indices, image_size):
    """Decode dense calibration samples sequentially without retaining the entire video."""
    with closing(SequentialVideoReader(dataset / 'cameras/camera0/video.mp4', image_size)) as reader:
        for i in indices:
            yield i, reader.read(int(rows[i]['camera0_frame_index']))
