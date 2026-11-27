"""Spot eligibility, Gaussian halos, tie order and boundary distances are data."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'label_export/joint_refit'))
import image_alignment as alignment


def test_hand_blobs_matches_filtered_full_image(monkeypatch):
    monkeypatch.setattr(alignment, 'proj', lambda points, camera: points)
    rng = np.random.default_rng(7)
    for width in (255, 256, 333):
        image = rng.integers(0, 255, (215, width, 3), dtype=np.uint8)
        full = alignment.blobs(image)
        for center in ([9, 8], [126, 105], [width-4, 209]):
            points = center + rng.uniform(-3, 3, (24, 2))
            visible = points[(points > 5).all(1)]
            subset = lambda a: a[((a > visible.min(0)-35) & (a < visible.max(0)+35)).all(1)]
            assert subset(alignment.hand_blobs(image, {}, [points])).tobytes() == subset(full).tobytes()
    assert alignment.hand_blobs(image, {}, []).shape == (0, 2)


def test_batched_vote_retains_first_tie(monkeypatch):
    rng = np.random.default_rng(21)
    for dtype in (np.float32, np.float64):
        for points in (rng.uniform(30, 60, (24, 2)).astype(dtype), np.zeros((12, 2), dtype)):
            blobs = np.concatenate([points+1, points-1, points+2.5, points+30])
            monkeypatch.delenv('EGO_FAST_IMAGE_ALIGNMENT', raising=False)
            expected = alignment.vote(points, blobs)
            monkeypatch.setenv('EGO_FAST_IMAGE_ALIGNMENT', '1')
            actual = alignment.vote(points, blobs)
            assert expected[0].tobytes() == actual[0].tobytes() and expected[1:] == actual[1:]
