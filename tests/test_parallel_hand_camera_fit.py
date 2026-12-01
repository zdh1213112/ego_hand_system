"""Independent camera tasks retain camera order and propagate worker failures."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'label_export/pipeline'))
from recordings import physical_evidence
from stages.independent import task_pool


def synthetic_dots(native, camera, calibration, transform, frames, side, targets, valid, normals):
    dots = np.zeros((len(frames), 20, 2), dtype=np.float32)
    dots[..., 0] = camera
    dots[..., 1] = np.array(frames)[:, None]
    return dots


def test_camera_order_matches_serial_execution():
    times = [9, 17, 22]
    frames = {t: {f'camera{c}_frame_index': 10 * t + c for c in range(4)} for t in times}
    geometry = (None, [None] * 4, [None] * 4, frames)
    with patch.object(physical_evidence, 'camera_spots', synthetic_dots):
        reference = physical_evidence.collect(geometry, 1, times, None, None, None)
        with task_pool(True, 2) as apply:
            actual = physical_evidence.collect(geometry, 1, times, None, None, None, camera_tasks=apply)
            with pytest.raises(ZeroDivisionError):
                apply(divmod, [(0, 0)])
    assert actual.dtype == reference.dtype == np.float32
    assert actual.shape == (3, 4, 20, 2)
    assert actual.tobytes() == reference.tobytes()
    np.testing.assert_array_equal(actual[1, :, 0, 1], [170, 171, 172, 173])


@pytest.mark.parametrize('free_gib,total_gib,allowed',[(16,24,True),(7,24,False),(3,6,False),(4,8,True)])
def test_cuda_workers_respect_available_memory(monkeypatch,free_gib,total_gib,allowed):
    import torch
    from stages.independent import parallel_hands_available
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda:(free_gib*1024**3,total_gib*1024**3))
    assert parallel_hands_available() is allowed
