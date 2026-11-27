"""Associate independent reflective markers to measured guides in original RGB pixels."""
import cv2
import numpy as np
from scipy.spatial import cKDTree


def surface_normals(vertices, faces, attachments):
    triangles = vertices[..., faces[attachments[1:]], :]
    return np.cross(triangles[..., 1, :] - triangles[..., 0, :], triangles[..., 2, :] - triangles[..., 0, :])


def facing(points, normals, transform, side):
    rotation, translation = transform
    origin = -rotation.T @ translation
    mirror = np.array([1 if side else -1, 1, 1])
    return np.sum(normals*mirror*(origin-points*mirror),axis=-1) > 0


def match(image, guide, front):
    height,width=image.shape[:2]
    good = np.isfinite(guide).all(1) & (guide >= 5).all(1) & (guide < [width-5,height-5]).all(1)
    ids=np.flatnonzero(good)
    result=np.full_like(guide,np.nan,dtype=float)
    if not len(ids):return result
    xy=guide[ids]
    lo=np.maximum(np.floor(xy.min(0)-12).astype(int),0)
    hi=np.minimum(np.ceil(xy.max(0)+13).astype(int),[width,height])
    crop=image[lo[1]:hi[1],lo[0]:hi[0]]
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY) if crop.ndim==3 else crop
    gray=gray.astype(np.float32)
    core=cv2.GaussianBlur(gray,(0,0),1.25)
    dog=core-cv2.GaussianBlur(gray,(0,0),4.)
    peaks=(dog>=8)&(core>=75)&(dog==cv2.dilate(dog,np.ones((3,3),np.uint8)))
    count,_,_,centres=cv2.connectedComponentsWithStats(peaks.astype(np.uint8))
    if count<=1:return result
    dots=centres[1:]+lo
    distances,nearest=cKDTree(dots).query(xy,k=2)
    separation=cKDTree(xy).query(xy,k=2)[0][:,1]
    valid=front[ids] & (separation>=6) & (distances[:,0]<=3.5) & (distances[:,1]-distances[:,0]>=2)
    owners=cKDTree(xy).query(dots)[1]
    for i in np.flatnonzero(valid):
        peak=nearest[i,0]
        if owners[peak]!=i:continue
        x,y=np.rint(dots[peak]-lo).astype(int)
        local=dog[max(0,y-5):y+6,max(0,x-5):x+6]
        weights=np.maximum(local-max(2.,float(dog[y,x])*.15),0.)
        if weights.sum()<=0:continue
        ys,xs=np.indices(local.shape)
        pts=np.column_stack([xs.ravel(),ys.ravel()])
        w=weights.ravel()/weights.sum()
        centered=pts-np.sum(pts*w[:,None],axis=0)
        axes=np.linalg.eigvalsh(centered.T@(centered*w[:,None]))
        if axes[0]>0 and axes[1]<=3.5*axes[0]:
            result[ids[i]]=dots[peak]
    return result


def status(count,views,after,before,*,fast=False):
    if count<(4 if fast else 2) or views<2 or not np.isfinite(after):
        return 'indeterminate'
    if fast:
        supported=np.isfinite(before) and after<=before+.02
    else:
        supported=after<=2.5 and (not np.isfinite(before) or after<=before+.2)
    return 'supported' if supported else 'rejected'


def anatomy_decision(sdk, optical, valid_markers, max_residual):
    if sdk=='supports':return True,'sdk_supports'
    if sdk=='disagrees':
        return (True,'optics_overrides_sdk') if optical=='supported' else (False,'sdk_disagrees_optics_'+optical)
    if optical=='supported':return True,'sdk_missing_optics_supported'
    if optical=='rejected':return False,'sdk_missing_optics_rejected'
    return bool(valid_markers>=3 and np.isfinite(max_residual) and max_residual<=5),'sdk_missing_optics_indeterminate'
