#!/usr/bin/env python3
"""Glove contours for the calibration sample only, decoded in order and processed in parallel.

Per-view segmentation is the same as label_export/pipeline/calibration/personal_hand_calibration/image_constraints.py, but only
for the syncs keyframe selection can use (the frames in --sample), instead of every baseline frame. Frames are read
forward instead of seeking for each one, and camera/sync chunks run in separate processes. The output layout
(data.js, observations.json, images/, masks/) is what select_keyframes.py reads; preview crops are not written.
"""
import argparse, csv, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
TOOLS = Path(__file__).resolve().parents[2] / 'label_export/pipeline/calibration'
sys.path.insert(0, str(TOOLS / 'personal_hand_calibration'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import native_jpegs
import image_constraints as ic  # noqa: E402  (sets up the calibration tool import paths)
from context import load_context  # noqa: E402
sys.path.insert(0, str(TOOLS / 'full_silhouette'))
from contour_masks import pack_mask

HANDS = ['left', 'right']
MAX_FORWARD = 40  # read forward over gaps up to this many frames, otherwise seek


def load(directory):
    return [np.load(directory / f'{h}_pilot.npz') if (directory / f'{h}_pilot.npz').is_file() else None for h in HANDS]


def boundary_vertices(uv, faces, shape, wrist, axis, *, local=False):
    height, width = shape
    triangles = np.rint(uv[faces]).astype(np.int32)
    idx = np.rint(uv).astype(int)
    inside = (idx[:, 0] >= 0) & (idx[:, 0] < width) & (idx[:, 1] >= 0) & (idx[:, 1] < height)
    ids = np.flatnonzero(inside)
    x0, y0, x1, y1 = 0, 0, width, height
    if local and len(triangles) and np.isfinite(uv).all() and np.abs(uv).max() < 2**29:
        if not len(ids):
            return ids
        # Include isolated vertices queried below as well as all triangle edges.
        # Five pixels cover the gradient radius and the < 2.5 chamfer neighborhood.
        x0, y0 = np.maximum(0, idx.min(axis=0) - 5)
        x1, y1 = np.minimum([width, height], idx.max(axis=0) + 6)
        triangles = triangles - np.asarray([x0, y0], dtype=np.int32)
    mask = np.zeros((y1-y0, x1-x0), np.uint8)
    for triangle in triangles:
        cv2.fillConvexPoly(mask, triangle, 1)
    edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    distance = cv2.distanceTransform(1-edge, cv2.DIST_L2, 3)
    close = distance[idx[ids, 1]-y0, idx[ids, 0]-x0] < 2.5
    distal = (uv[ids] - wrist) @ axis / max(np.linalg.norm(axis), 1e-9) > 8
    return ids[close & distal]


def chunk(cam, syncs, a):
    """Process one camera over an ordered list of syncs; returns (records, rejected) in sync/side order."""
    cv2.setNumThreads(1)
    ds = load_context(a.context)['dataset']; tracks = load(a.source); sample = load(a.sample)
    archive_masks = os.environ.get('EGO_FAST_CONTOUR_MASK_ARCHIVE') == '1'
    if archive_masks:
        # Avoid inflating the same compressed track member for each camera frame.
        fields = ('pair_indices', 'target24', 'joints', 'vertices', 'faces', 'calibration_mask')
        tracks = [{k: z[k] for k in fields} if z is not None else None for z in tracks]
    maps = [{int(f): i for i, f in enumerate(z['pair_indices'])} if z is not None else {} for z in tracks]
    wanted = [set(int(f) for f in z['pair_indices']) if z is not None else set() for z in sample]
    with (ds / 'multiview_frames.csv').open() as f: frames = list(csv.DictReader(f))
    C0 = ic.CameraCalibration.load(ds / 'calibration/camera0.json'); C = ic.CameraCalibration.load(ds / 'calibration' / f'{cam}.json')

    def proj(q, side):
        q = q.copy(); q[:, 0] *= (-1 if side == 0 else 1); base = q @ C0.T_base_camera[:3, :3].T + C0.T_base_camera[:3, 3]
        xyz = (base - C.T_base_camera[:3, 3]) @ C.T_base_camera[:3, :3]; uv, _ = ic.project_points(C, xyz); return uv, xyz[:, 2]

    cap = cv2.VideoCapture(str(ds / 'cameras' / cam / 'video.mp4')); pos = -1; records, rejected = [], []
    archive = native_jpegs.Writer(a.output,97) if getattr(a, 'index_contour_frames', False) else None
    for sync in syncs:
        fi = int(frames[sync][cam + '_frame_index'])
        if pos < fi <= pos + MAX_FORWARD:
            for _ in range(fi - pos - 1): cap.grab()
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, image = cap.read(); pos = fi
        if not ok: raise RuntimeError(f'Image missing: {cam} sync {sync}')
        written = False
        for side, z in enumerate(tracks):
            if z is None or sync not in maps[side] or sync not in wanted[side]: continue
            i = maps[side][sync]; seed, depth = proj(z['target24'][i], side); j, _ = proj(z['joints'][i], side); other = np.empty((0, 2))
            if sync in maps[1 - side]:
                other, od = proj(tracks[1 - side]['target24'][maps[1 - side][sync]], 1 - side); other = other[(od > .03) & np.isfinite(other).all(1)]
            if (depth < .03).any() or not np.isfinite(seed).all() or ((seed < 0).any(1) | (seed[:, 0] >= image.shape[1]) | (seed[:, 1] >= image.shape[0])).sum() > 2:
                rejected.append(dict(camera=cam, sync=sync, side=side, reason='partial_or_behind_camera')); continue
            axis = j[[5, 9, 13, 17]].mean(0) - j[0]; obs, why = ic.segment(image, seed, other, j[0], axis)
            if obs is None: rejected.append(dict(camera=cam, sync=sync, side=side, reason=why)); continue
            uv, _ = proj(z['vertices'][i], side)
            ids = boundary_vertices(uv, z['faces'], image.shape[:2], j[0], axis,
                                    local=os.environ.get('EGO_FAST_LOCAL_CONTOURS') == '1')
            if len(ids) < 25: rejected.append(dict(camera=cam, sync=sync, side=side, reason='insufficient_mesh_boundary')); continue
            stem = f'{cam}_{sync:06d}'
            if not written:
                name = f'images/{stem}.jpg'
                if archive is not None:
                    archive.add(name, ds/'cameras'/cam/'video.mp4', fi)
                elif not cv2.imwrite(str(a.output / name), image, [cv2.IMWRITE_JPEG_QUALITY, 97]):
                    raise OSError(name)
                written = True
            name = f'{stem}_{side}'
            if archive_masks:
                mask_path = f'masks.npz#{name}'
            else:
                mask_path = f'masks/{name}.png'
                rgba = np.zeros((*image.shape[:2], 4), np.uint8)
                rgba[:, :, 3] = obs['mask'] * 255
                cv2.imwrite(str(a.output / mask_path), rgba)
            records.append(dict(camera=cam, sync=sync, side=side, accepted=True, replay_exact=True, mask=mask_path, image=f'images/{stem}.jpg',
                                calibration=bool(z['calibration_mask'][i]), points=obs['points'].tolist(), boundary_vertices=ids.tolist(), stable_fraction=obs['stable_fraction'],
                                component_marker_hits=obs['component_marker_hits'], preview=None, K=C.K.tolist(), D=C.distortion.tolist(),
                                T_base_camera=C.T_base_camera.tolist(), T_base_cam0=C0.T_base_camera.tolist()))
            if archive_masks:
                records[-1]['packed_mask'] = pack_mask(obs['mask'])
    cap.release()
    if archive is not None:
        archive.close()
    return records, rejected


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--context', type=Path, required=True)
    ap.add_argument('--source', type=Path, required=True, help='baseline fit in <hand>_pilot.npz form (meshes and markers)')
    ap.add_argument('--sample', type=Path, required=True, help='prepare_source.py output; only its frames are segmented')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=min(16, os.cpu_count() or 4))
    ap.add_argument('--index-contour-frames', action='store_true')
    a = ap.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    archive_masks = os.environ.get('EGO_FAST_CONTOUR_MASK_ARCHIVE') == '1'
    a.output.mkdir(parents=True)
    if a.index_contour_frames:
        native_jpegs.initialize(a.output)
    else:
        (a.output / 'images').mkdir()
    if not archive_masks:
        (a.output / 'masks').mkdir()
    sample = load(a.sample)
    if not any(z is not None for z in sample): raise ValueError('sample has no hand')
    syncs = sorted(set().union(*[set(int(f) for f in z['pair_indices']) for z in sample if z is not None]))
    per_cam = max(1, a.workers // 4); jobs = []
    if os.environ.get('EGO_FAST_WORKERS') == '1':
        per_cam = 1  # Workers may change, video seek boundaries must not.
    for cam in [f'camera{i}' for i in range(4)]:
        for part in np.array_split(np.asarray(syncs), per_cam):
            if len(part): jobs.append((cam, [int(s) for s in part]))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(chunk, [c for c, _ in jobs], [s for _, s in jobs], [a] * len(jobs)))
    key = lambda r: (r['camera'], r['sync'], r['side'])
    records = sorted([r for rec, _ in results for r in rec], key=key); rejected = sorted([r for _, rej in results for r in rej], key=key)
    if archive_masks:
        masks = {r['mask'].split('#', 1)[1]: r.pop('packed_mask') for r in records}
        np.savez(a.output / 'masks.npz', **masks)
    for cam in [f'camera{i}' for i in range(4)]: print(cam, 'accepted', sum(r['camera'] == cam for r in records), flush=True)
    data = dict(schema='automatic_native_contours_v1', records=records, rejected=rejected, sampled_syncs=len(syncs),
                limitations=['Color-threshold proposals are not independently verified silhouettes.',
                             'NOKOV projection chooses component identity; baseline mesh determines distal wrist exclusion and initial silhouette vertex indices.',
                             'Shared hand components are rejected; no per-pixel occlusion model.', 'No inferred fingertip identities are used.',
                             'Only the calibration sample frames are segmented.'])
    (a.output / 'observations.json').write_text(json.dumps(data))
    if not a.index_contour_frames:
        (a.output / 'data.js').write_text('window.CONTOUR_AUDIT=' + json.dumps(dict(report={}, records=records), separators=(',', ':')) + ';\n')
    print('DONE', len(records), 'contours from', len(syncs), 'sampled syncs', flush=True)


if __name__ == '__main__': main()
