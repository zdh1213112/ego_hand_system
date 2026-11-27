#!/usr/bin/env python3
"""Per-frame rigid correction of the NOKOV -> camera alignment from marker blobs detected in the original images.

Projected NOKOV markers miss the marker blobs in the images by ~5 px, by a different amount every frame but the same
for both hands and consistent across cameras: a per-frame error of the mocap-to-camera transform (~6 mm / 1 deg), not
of the hand markers. For every sync, match projected markers of both hands to bright blobs in all cameras (per-view
translation voting), solve one 6-DoF correction in camera0 space, re-match under the correction and re-solve.
Writes a copy of the source fit with corrected target24 / finger0_target; uncorrected frames are flagged.
"""
import argparse, csv, json, multiprocessing, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np, torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'label_export/pipeline/calibration/full_silhouette'), str(ROOT / 'label_export/pipeline/calibration/personal_hand_calibration')]
from render_masks import project_native
from context import load_context


def blobs(im):
    if im is None: return np.zeros((0, 2), np.float32)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32); dog = cv2.GaussianBlur(g, (0, 0), 1.3) - cv2.GaussianBlur(g, (0, 0), 4)
    ys, xs = np.nonzero((dog == cv2.dilate(dog, np.ones((5, 5), np.uint8))) & (dog > 6)); return np.c_[xs, ys].astype(np.float32)


def hand_blobs(image, camera, hands):
    """Find the same eligible row-major maxima, including at the physical image border."""
    if image is None:
        return blobs(None)
    clouds = []
    for points in hands:
        pixels = proj(points, camera)
        good = pixels[(pixels[:, 0] > 5) & (pixels[:, 1] > 5)
                      & (pixels[:, 0] < 1915) & (pixels[:, 1] < 1195)]
        if len(good) >= 8:
            clouds.append(good)
    if not clouds:
        return blobs(None)
    points = np.concatenate(clouds)
    height, width = image.shape[:2]
    lo = np.maximum(0, np.floor(points.min(0) - 35).astype(int))
    hi = np.minimum([width, height], np.ceil(points.max(0) + 35).astype(int) + 1)
    if np.any(lo >= hi):
        return blobs(None)
    # OpenCV's float Gaussian has radius round(4*sigma); dilation adds two pixels.
    x0, y0 = np.maximum(0, lo - 18)
    x1, y1 = np.minimum([width, height], hi + 18)
    spots = blobs(image[y0:y1, x0:x1]) + np.array([x0, y0], np.float32)
    return spots[((spots >= lo) & (spots < hi)).all(axis=1)]


def proj(X, rec):
    if os.environ.get('EGO_BATCH_FAST_ALIGNMENT_SOLVER') == '1':
        from kb_alignment import camera_parameters, project
        return project(X, camera_parameters(rec))
    return project_native(torch.as_tensor(X[None], dtype=torch.float64), [rec], 1)[0][0].numpy()  # physical camera0 points


def apply(X, p, c): return (X - c) @ Rot.from_rotvec(p[:3]).as_matrix().T + c + p[3:]


def vote(P, B, radius=30, tol=2.5):
    d = (B[None] - P[:, None]).reshape(-1, 2); d = d[np.linalg.norm(d, axis=1) < radius]
    if not len(d): return None
    if os.environ.get('EGO_FAST_IMAGE_ALIGNMENT') == '1':
        # Restrict scratch size while preserving offset order, float dtype and ties.
        size = max(1, min(64, 65536 // (len(P) * len(B))))
        counts = []
        for start in range(0, len(d), size):
            shifted = P[None, :, :] + d[start:start + size, None, :]
            distances = np.linalg.norm(B[None, None, :, :] - shifted[:, :, None, :], axis=-1)
            counts.append((distances.min(axis=2) < tol).sum(axis=1))
        sc = np.concatenate(counts)
    else:
        sc = np.array([(np.linalg.norm(B[None] - (P + o)[:, None], axis=-1).min(1) < tol).sum() for o in d])
    b = sc.argmax()
    far = sc[np.linalg.norm(d - d[b], axis=1) > 6]; return d[b], int(sc[b]), int(far.max()) if len(far) else 0


def match(P, B, tol):
    D = np.linalg.norm(B[None] - P[:, None], axis=-1); j = D.argmin(1); return j, D[np.arange(len(P)), j] < tol


def solve(views, c):
    if os.environ.get('EGO_BATCH_FAST_ALIGNMENT_SOLVER') == '1':
        from kb_alignment import RigidResidual
        residual = RigidResidual(views, c)
        return least_squares(residual, np.zeros(6), jac=residual.jac, loss='soft_l1', f_scale=2.).x
    def f(p): return np.r_[np.concatenate([(proj(apply(v['X'], p, c), v['rec']) - v['uv']).ravel() for v in views]), p[:3] / .02, p[3:] / .02]
    return least_squares(f, np.zeros(6), loss='soft_l1', f_scale=2.).x


MAX_FORWARD = 40  # decode forward over gaps up to this many frames instead of seeking (seeking costs ~40 ms per frame)


def _worker_init():
    cv2.setNumThreads(1); torch.set_num_threads(1)


def detect(video, items, camera=None, hands=None):
    """Marker blobs for [(sync, frame_index), ...] of one camera, read in frame order."""
    cap = cv2.VideoCapture(str(video)); pos = -1; out = {}
    for s, fi in items:
        if pos < fi <= pos + MAX_FORWARD:
            for _ in range(fi - pos - 1): cap.grab()
            ok, im = cap.read()
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, im = cap.read()
        pos = fi
        out[s] = hand_blobs(im if ok else None, camera, hands[s]) if hands is not None else blobs(im if ok else None)
    cap.release(); return out


def solve_sync(s, rs, phys, cache, min_points, max_rms_px):
    """One sync: vote, match and solve the rigid correction. Returns (row, (p, c) or None)."""
    views = []
    for r in rs:
        X = phys[r['side']]; P = proj(X, r); ok = (P[:, 0] > 5) & (P[:, 1] > 5) & (P[:, 0] < 1915) & (P[:, 1] < 1195); B = cache[r['camera']]
        if ok.sum() < 8 or not len(B): continue
        B = B[(B[:, 0] > P[ok, 0].min() - 35) & (B[:, 0] < P[ok, 0].max() + 35) & (B[:, 1] > P[ok, 1].min() - 35) & (B[:, 1] < P[ok, 1].max() + 35)]
        if len(B) < 5: continue
        views.append(dict(rec=r, Xall=X[ok], B=B, v=vote(P[ok], B)))
    seed = [v for v in views if v['v'] and v['v'][1] >= 9 and v['v'][1] - v['v'][2] >= 3]
    row = dict(sync=int(s), views=len(views), seed_views=len(seed), corrected=False); result = None
    if seed:
        c = np.concatenate([v['Xall'] for v in views]).mean(0)
        for v in seed:
            P = proj(v['Xall'], v['rec']) + v['v'][0]; j, m = match(P, v['B'], 2.5); v['X'], v['uv'] = v['Xall'][m], v['B'][j[m]]
        p = solve(seed, c)
        for _ in range(2):  # re-match every view under the current correction
            use = []
            for v in views:
                j, m = match(proj(apply(v['Xall'], p, c), v['rec']), v['B'], 3.)
                if m.sum() >= 6: v['X'], v['uv'] = v['Xall'][m], v['B'][j[m]]; use.append(v)
            if not use: break
            p = solve(use, c)
        if use:
            e0 = np.concatenate([np.linalg.norm(proj(v['X'], v['rec']) - v['uv'], axis=1) for v in use]); e1 = np.concatenate([np.linalg.norm(proj(apply(v['X'], p, c), v['rec']) - v['uv'], axis=1) for v in use])
            row.update(points=len(e1), used_views=len(use), px_before=float(np.sqrt((e0 ** 2).mean())), px_after=float(np.sqrt((e1 ** 2).mean())), rotation_deg=float(np.degrees(np.linalg.norm(p[:3]))), translation_mm=float(np.linalg.norm(p[3:]) * 1000))
            if len(e1) >= min_points and row['px_after'] <= max_rms_px: row['corrected'] = True; result = (p, c)
    return row, result


def solve_chunk(jobs, min_points, max_rms_px):
    return [solve_sync(*job, min_points, max_rms_px) for job in jobs]


def main():
    ap = argparse.ArgumentParser()
    for n in ['context', 'selection', 'source', 'skeleton', 'output']: ap.add_argument('--' + n, type=Path, required=True)
    ap.add_argument('--min-points', type=int, default=12); ap.add_argument('--max-rms-px', type=float, default=2.5)
    ap.add_argument('--workers', type=int, default=min(16, os.cpu_count() or 4))
    a = ap.parse_args(); a.output.mkdir(parents=True)
    recs = json.loads(a.selection.read_text())['records']; sk = np.load(a.skeleton); assert str(sk['geometry_space']) == 'physical_camera0'
    present = [h for h in ['left', 'right'] if (a.source / f'{h}_pilot.npz').is_file()]
    if not present: raise ValueError('source has no hand fit')
    z = {h: dict(np.load(a.source / f'{h}_pilot.npz')) for h in present}; mirror = {0: np.array([-1., 1, 1]), 1: np.ones(3)}
    phys = {}  # (side, sync) -> 24 physical marker positions
    for h in z:
        side = ['left', 'right'].index(h)
        for i, s in enumerate(z[h]['pair_indices']): phys[(side, int(s))] = z[h]['target24'][i].astype(np.float64) * mirror[side]
    # Every fitted sync is checked in all four cameras, read from the original videos (camera parameters are constant per camera).
    c0 = load_context(a.context); frames = list(csv.DictReader((c0['dataset'] / 'multiview_frames.csv').open())); cams = {}
    for r in recs: cams.setdefault(r['camera'], r)
    syncs = sorted({s for _, s in phys}); workers = max(1, a.workers); per_cam = max(1, workers // max(1, len(cams)))
    if os.environ.get('EGO_FAST_WORKERS') == '1':
        per_cam = 1  # Preserve the original workers=2 decode and seek sequence.
    ctx = multiprocessing.get_context('spawn'); cache = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_worker_init) as pool:
        futures = []
        for cam in sorted(cams):
            items = [(s, int(frames[s][f'{cam}_frame_index'])) for s in syncs]; items.sort(key=lambda x: x[1])
            for part in np.array_split(np.arange(len(items)), per_cam):
                if len(part):
                    batch = [items[k] for k in part]
                    hands = None
                    if os.environ.get('EGO_FAST_IMAGE_ALIGNMENT') == '1':
                        hands = {s: [phys[side, s] for side in (0, 1) if (side, s) in phys] for s, _ in batch}
                    futures.append((cam, pool.submit(detect, c0['dataset'] / 'cameras' / cam / 'video.mp4',
                                                     batch, cams[cam], hands)))
        for cam, f in futures:
            for s, b in f.result().items(): cache[(cam, s)] = b
        jobs = []
        for s in syncs:
            rs = [dict(cams[cam], side=side, sync=s) for cam in sorted(cams) for side in (0, 1) if (side, s) in phys]
            jobs.append((s, rs, {side: phys[(side, s)] for side in (0, 1) if (side, s) in phys}, {cam: cache[(cam, s)] for cam in sorted(cams)}))
        n = max(1, min(len(jobs), workers * 4)); size = -(-len(jobs) // n); chunks = [jobs[k:k + size] for k in range(0, len(jobs), size)]
        results = [r for part in pool.map(solve_chunk, chunks, [a.min_points] * len(chunks), [a.max_rms_px] * len(chunks)) for r in part]
    corr, rows = {}, []
    for row, result in sorted(results, key=lambda x: x[0]['sync']):
        rows.append(row)
        if result is not None: corr[row['sync']] = result
    for h in z:
        side = ['left', 'right'].index(h)
        pairs = z[h]['pair_indices']; f0 = sk['positions_cam0_m'][side][pairs, 1].copy(); t = z[h]['target24'].copy(); flag = np.zeros(len(pairs), bool)
        for i, s in enumerate(pairs):
            if int(s) in corr:
                p, c = corr[int(s)]; t[i] = apply(t[i].astype(np.float64) * mirror[side], p, c) * mirror[side]; f0[i] = apply(f0[i], p, c); flag[i] = True
        z[h].update(target24_uncorrected=z[h]['target24'], target24=t.astype(np.float32), finger0_target=(f0 * mirror[side]).astype(np.float32), image_alignment_corrected=flag)
        np.savez_compressed(a.output / f'{h}_pilot.npz', **z[h]); print(h, 'frames', len(pairs), 'corrected', int(flag.sum()), flush=True)
    ok = [r for r in rows if r['corrected']]
    summary = dict(source=str(a.source.resolve()), approved_for_training=False, syncs=len(rows), corrected_syncs=len(ok),
                   px_rms_before_median=float(np.median([r['px_before'] for r in ok])), px_rms_after_median=float(np.median([r['px_after'] for r in ok])),
                   rotation_deg_median=float(np.median([r['rotation_deg'] for r in ok])), translation_mm_median=float(np.median([r['translation_mm'] for r in ok])), frames=rows)
    (a.output / 'image_alignment.json').write_text(json.dumps(summary, indent=1)); print({k: v for k, v in summary.items() if k != 'frames'}, flush=True)


if __name__ == '__main__': main()
