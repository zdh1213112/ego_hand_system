import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'label_export/joint_refit'))
from contours_parallel import boundary_vertices


def test_local_raster_preserves_boundary_indices():
    rng = np.random.default_rng(33)
    faces = rng.integers(0, 80, size=(160, 3), dtype=np.int32)
    for size in [(99, 177), (163, 202)]:
        for center in [(0, 0), (100.5, 75.5), (202, 163), (-400, 100)]:
            uv = rng.uniform(-35, 35, (82, 2)) + center
            args = (uv, faces, size, np.array([-10, -10]), np.array([1., 1.]))
            assert boundary_vertices(*args, local=True).tobytes() == boundary_vertices(*args).tobytes()
