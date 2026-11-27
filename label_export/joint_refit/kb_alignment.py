"""Physical camera0 to native KB4 pixels and exact rigid-pose derivatives."""
import numpy as np
from scipy.spatial.transform import Rotation


def skew(v):
    x, y, z = np.moveaxis(v, -1, 0)
    zero = np.zeros_like(x)
    return np.stack((zero,-z,y,z,zero,-x,-y,x,zero), -1).reshape(v.shape[:-1]+(3,3))


def camera_parameters(record):
    base = np.asarray(record['T_base_cam0'], dtype=np.float64)
    camera = np.asarray(record['T_base_camera'], dtype=np.float64)
    inverse = camera[:3, :3].T
    return (inverse @ base[:3, :3], inverse @ (base[:3, 3]-camera[:3, 3]),
            np.asarray(record['K'], dtype=np.float64), np.asarray(record['D'], dtype=np.float64).reshape(4))


def project(points, params, derivatives=False):
    rotation, offset, intrinsics, distortion = params
    camera = (rotation @ points[..., None])[..., 0]+offset
    z = np.maximum(camera[:, 2], 1e-5)
    xy = camera[:, :2]/z[:, None]
    radius = np.maximum(np.linalg.norm(xy, axis=1), 1e-9)
    theta = np.arctan(radius)
    t2 = theta**2
    a, b, c, d = np.moveaxis(distortion, -1, 0)
    scale = theta*(1+t2*(a+t2*(b+t2*(c+t2*d))))/radius
    focal = intrinsics[..., (0, 1), (0, 1)]
    uv = focal*xy*scale[:, None] + intrinsics[..., :2, 2]
    if not derivatives:
        return uv
    slope = (1+t2*(3*a+t2*(5*b+t2*(7*c+9*d*t2))))/(1+radius**2)
    radial = np.where(radius > 1e-9, (slope-scale)/radius**2, 0.)
    jxy = scale[:, None, None]*np.eye(2) + radial[:, None, None]*xy[:, :, None]*xy[:, None, :]
    perspective = np.empty((len(points), 2, 3))
    perspective[:, :, :2] = np.eye(2)/z[:, None, None]
    perspective[:, :, 2] = -xy/z[:, None]*(camera[:, 2:3] > 1e-5)
    return uv, (focal[..., :, None]*jxy) @ perspective @ rotation


class RigidResidual:
    def __init__(self, views, centre):
        self.centre = centre
        self.points = np.concatenate([v['X'] for v in views])-centre
        self.observed = np.concatenate([v['uv'] for v in views])
        groups = [camera_parameters(v['rec']) for v in views]
        self.params = tuple(np.concatenate([np.broadcast_to(param, (len(v['X']),)+param.shape)
                             for v, param in zip(views, components)]) for components in zip(*groups))

    def __call__(self, p):
        rotated = Rotation.from_rotvec(p[:3]).apply(self.points)
        uv = project(rotated+self.centre+p[3:], self.params)
        return np.concatenate(((uv-self.observed).ravel(), p/.02))

    def jac(self, p):
        rotated = Rotation.from_rotvec(p[:3]).apply(self.points)
        _, projection = project(rotated+self.centre+p[3:], self.params, derivatives=True)
        angle = np.linalg.norm(p[:3])
        cross = skew(p[:3])
        # Left Jacobian of SO(3), with its Taylor limit at the origin.
        a = .5*np.sinc(angle/(2*np.pi))**2
        b = (1/6-angle**2/120) if angle < 1e-3 else (angle-np.sin(angle))/angle**3
        left = np.eye(3)+a*cross+b*(cross@cross)
        rotation = projection @ (-skew(rotated) @ left)
        return np.vstack((np.concatenate((rotation, projection), axis=2).reshape(-1, 6), np.eye(6)/.02))
