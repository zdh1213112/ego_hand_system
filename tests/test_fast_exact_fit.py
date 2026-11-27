from types import SimpleNamespace

import numpy as np
import pytest
import torch

import fit_mano_sequence as fit


class TinyHand(torch.nn.Module):
    faces_tensor = torch.tensor([[0, 1, 2]], dtype=torch.long)

    def forward(self, betas, global_orient, hand_pose, transl, **kwargs):
        axis = torch.linspace(-.02, .02, 21, device=transl.device)[None, :, None]
        joints = axis + transl[:, None] + .01 * (global_orient + hand_pose + betas[:, :3])[:, None]
        return SimpleNamespace(joints=joints, vertices=joints)


def inputs():
    view = dict(K=np.diag([900., 900., 1.]), rotation=np.eye(3), translation=np.zeros(3),
                distortion=np.array([.1, -.002, .0001, .00001]))
    target = np.ones((4, 21, 3), np.float32)*[.02, .01, .3]
    target[:, 5, :] = np.nan
    pixels = np.ones((4, 21, 2), np.float32)*120
    pixels[1, 0] = np.nan
    return dict(positions=target, valid=np.isfinite(target).all(-1), confidence=np.ones((4, 21)),
                left_px=pixels, right_px=pixels, native_views={'left': view, 'right':view})


@pytest.mark.parametrize('weights', [(0, 0, 0), (.01, 0, 0), (0, .01, 0), (0, 0, .01)])
def test_native_zero_weight_fits_and_final_diagnostics_match_bytes(monkeypatch, weights):
    args = SimpleNamespace(pca_components=3, shape_frames=4, shape_iterations=2, pose_iterations=3,
                           pose_window=4, pose_overlap=1, rigid_initialization=False, learning_rate=.004,
                           w_3d=1., w_2d=weights[0], w_pinch=weights[1], w_contact_tips=weights[2],
                           w_pose=.001, w_shape=.001)
    obs = inputs()
    assert fit.bounded_zero_loss_inputs(obs, args)
    monkeypatch.delenv('EGO_FAST_SKIP_ZERO_TERMS', raising=False)
    ref = fit.optimize_track(TinyHand(), obs, args, 'cpu')
    monkeypatch.setenv('EGO_FAST_SKIP_ZERO_TERMS', '1')
    got = fit.optimize_track(TinyHand(), obs, args, 'cpu')
    assert ref.keys() == got.keys()
    for key, original in ref.items():
        a, b = np.asarray(original), np.asarray(got[key])
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), key


def test_nonfinite_or_unbounded_inputs_keep_reference_path():
    for field, value in [('confidence', np.nan), ('positions', np.inf), ('right_px', 1e29)]:
        obs = inputs()
        obs[field].flat[0] = value
        assert not fit.bounded_zero_loss_inputs(obs, SimpleNamespace())
