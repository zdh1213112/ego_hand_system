import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
PIPE = REPO / 'label_export/pipeline'


@pytest.fixture
def triangle(monkeypatch):
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('CUDA silhouette renderer required')
    monkeypatch.syspath_prepend(str(PIPE / 'calibration/full_silhouette'))
    from render_masks import dr, ordered_mask
    strict = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        points = torch.tensor([[[-.567, -.457, .03, 1], [.413, -.371, .03, 1], [-.064, .614, .03, 1]]],
                              device='cuda', dtype=torch.float64, requires_grad=True)
        faces = torch.tensor([[0, 1, 2]], device='cuda', dtype=torch.int32)
        context = dr.RasterizeCudaContext()
        def render(vertices):
            return ordered_mask(vertices, faces, 48, context)
        mask = render(points)
        with torch.no_grad():
            clip = points.float()
            rast, _ = dr.rasterize(context, clip, faces, [48, 48], grad_db=False)
            native = dr.antialias((rast[..., 3:] > 0).float(), rast, clip, faces)[..., 0].flip(1)
            torch.testing.assert_close(mask.float(), native, atol=2e-6, rtol=0)
        active = torch.nonzero((mask > .25) & (mask < .75))
        assert len(active) >= 8
        pixels = tuple(active[::max(1, len(active)//12)].T)
        yield torch, points, render, pixels
    finally:
        torch.use_deterministic_algorithms(strict, warn_only=warn_only)


def test_unsigned_pixel_derivatives(triangle):
    torch, points, render, pixels = triangle
    values = render(points)[pixels]
    grads = torch.stack([torch.autograd.grad(v, points, retain_graph=True)[0][0, :, :2] for v in values])
    assert (grads.abs().amax(dim=0) > 0).all()
    with torch.no_grad():
        for vertex in range(3):
            for axis in range(2):
                delta = torch.zeros_like(points)
                delta[0, vertex, axis] = 1e-5
                measured = (render(points + delta)[pixels] - render(points - delta)[pixels]) / 2e-5
                assert (grads[:, vertex, axis] - measured).abs().max().item() < 1e-3


def test_sixteen_independent_backwards(triangle):
    torch, points, render, pixels = triangle
    gradients = [torch.autograd.grad(render(points.float())[pixels].sum(), points)[0].cpu().numpy()
                 for _ in range(16)]
    assert np.abs(gradients[0]).max() > 0
    assert np.ptp(np.stack(gradients), axis=0).max() == 0


def test_default_and_explicit_runtime(monkeypatch):
    monkeypatch.syspath_prepend(str(PIPE))
    from determinism.solver_determinism import child_environment
    defaults = yaml.safe_load((PIPE / 'defaults.yaml').read_text())
    assert defaults['deterministic_contour'] is False
    for base in (REPO / 'configs', REPO / 'label_export/configs'):
        signed = json.loads((base / 'native_nokov_v4.json').read_text())
        candidate = json.loads((base / 'native_nokov_v4_det.json').read_text())
        assert signed.get('deterministic_contour', defaults['deterministic_contour']) is False
        assert candidate == dict(signed, deterministic_contour=True)
    check = """import os, torch
assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
assert torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled()
assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
assert torch.get_float32_matmul_precision() == 'highest'
"""
    subprocess.run([sys.executable, '-Bc', check], env=child_environment(os.environ), check=True)



def test_strict_lower_median_preserves_ties_and_nan(monkeypatch):
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('CUDA calibration required')
    monkeypatch.syspath_prepend(str(REPO / 'scripts'))
    from fit_mano_sequence import median_values

    values = torch.tensor([[4., 1., 5.], [1., 1., float('nan')],
                           [3., 6., 2.], [2., 2., 1.]])
    monkeypatch.setenv('EGO_DETERMINISTIC_CONTOUR', '1')
    strict = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        actual = median_values(values.cuda(), dim=0)
        assert actual.is_cuda
        torch.testing.assert_close(actual.cpu(), values.median(dim=0).values,
                                   rtol=0, atol=0, equal_nan=True)
    finally:
        torch.use_deterministic_algorithms(strict, warn_only=warn_only)
