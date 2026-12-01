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


def test_archived_mask_preserves_all_pixels_and_refreshes_after_replacement(tmp_path):
    import cv2
    from contour_masks import pack_mask, read_mask

    rng = np.random.default_rng(92)
    masks = [np.zeros((43, 63), np.uint8), (rng.random((11, 17)) > .67).astype(np.uint8)]
    border = np.zeros((43, 65), np.uint8)
    border[0:4, -3:] = 1
    masks.append(border)
    archive = tmp_path / 'masks.npz'
    for i, mask in enumerate(masks):
        rgba = np.zeros((*mask.shape, 4), np.uint8)
        rgba[:, :, 3] = mask*255
        png = tmp_path / 'old.png'
        assert cv2.imwrite(str(png), rgba)
        fresh = tmp_path / f'new{i}.npz'
        np.savez(fresh, hand=pack_mask(mask))
        fresh.replace(archive)
        before, after = read_mask(png), read_mask(str(archive) + '#hand')
        assert after.shape == before.shape == mask.shape
        assert after.dtype == before.dtype == mask.dtype
        assert after.tobytes() == before.tobytes() == mask.tobytes()
