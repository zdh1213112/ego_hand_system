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


def test_dense_mask_cache_preserves_targets_weights_and_projection_gradients(tmp_path, monkeypatch):
    import cv2
    import torch
    import render_masks as masks

    monkeypatch.setattr(masks.dr, 'RasterizeCudaContext', lambda device: None)
    rgba = np.zeros((90, 110, 4), np.uint8)
    rgba[10:80, 25:77, 3] = 255
    path = tmp_path / 'mask.png'
    assert cv2.imwrite(str(path), rgba)
    records = [dict(sync=sync, mask=str(path), K=[[75,0,55],[0,76,40],[0,0,1]],
                    D=[.1,0,0,0], T_base_cam0=np.eye(4), T_base_camera=np.eye(4)) for sync in (10, 10, 11)]
    rng=np.random.default_rng(170)
    joints=rng.normal(0,.09,(2,21,3)); joints[:,:,2]+=1
    vertices=joints.copy()
    faces=np.array([[0,1,2]],np.int32)
    args=({10:0,11:1}, joints, vertices, faces, 0, 21, 'cpu')
    subsets=([records[0],records[2]],[records[1]],records)
    direct=[masks.FullMaskBatch(sub,*args) for sub in subsets]
    calls=[]; original=masks.prepare_view
    def prepare(*args):
        calls.append(args[0]); return original(*args)
    monkeypatch.setattr(masks,'prepare_view',prepare)
    cache={}
    cached=[masks.FullMaskBatch(sub,*args,prepared_views=cache) for sub in subsets]
    assert len(calls)==3 and not cache
    for old, new in zip(direct,cached):
        for field in ('frame','boxes','target','domain','outside','inside','weights','target_area'):
            assert torch.equal(getattr(old,field),getattr(new,field))
        for dtype in (torch.float64,torch.float32):
            v=torch.tensor(vertices,dtype=dtype,requires_grad=True)
            uv,z=old.project(v); grad,=torch.autograd.grad(uv.sum()+z.sum(),v)
            for _ in range(2):
                point,depth=new.project(v); got,=torch.autograd.grad(point.sum()+depth.sum(),v)
                assert torch.equal(uv,point) and torch.equal(z,depth) and torch.equal(grad,got)
