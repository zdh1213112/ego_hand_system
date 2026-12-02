"""Audit final exported physical poses against independently measured working-view evidence."""
import csv
import numpy as np

from .clear_spots import anatomy_decision, status
from .physical_evidence import AUDIT_FIELDS, errors, write_holdout


def sdk_state(angles, joint):
    if joint < 3:
        value = angles[joint]
        if not np.isfinite(value):
            return 'missing'
        return 'supports' if value < -12 else 'disagrees'
    pip, dip = angles[1:]
    if not np.isfinite([pip, dip]).all():
        return 'missing'
    return 'supports' if (pip > 7 and dip < -7) or (dip > 7 and pip < -7) else 'disagrees'


def final_optical_state(sdk, n, views, error, normal_pose_error):
    if sdk == 'disagrees' and not np.isfinite(normal_pose_error):
        evidence = status(n, views, error, np.nan)
        return 'indeterminate' if evidence == 'supported' else evidence
    return status(n, views, error, normal_pose_error if sdk == 'disagrees' else np.nan)


def corrected_final(track, fit, selected):
    joints = track['joints'].copy()
    mounts = track['predicted24'][:, 4:].copy()
    if selected:
        import torch
        from v4.fit import mount
        times = sorted(selected)
        idx = np.searchsorted(track['pair_indices'], times)
        np.testing.assert_array_equal(track['pair_indices'][idx], times)
        pi = [selected[t][0] for t in times]
        joints[idx] += fit['dj'][pi]
        vertices = torch.from_numpy(track['vertices'][idx] + fit['dv'][pi])
        triangles = torch.as_tensor(track['faces'][track['attachment_faces'][-4:]], dtype=torch.long)
        mounts[idx, -4:] = mount(vertices, triangles, torch.from_numpy(track['barycentric'][-4:]),
                                  torch.from_numpy(track['attachment_local_offsets_m'][-4:])).numpy()
    return joints, mounts


def audit(root, out, case, fit, selected):
    from anatomy_common import DIGITS, JOINTS, signed_flex
    from recordings.anatomy_audit import events
    from stages.signed import write_json
    from stages.fingerprint import digest
    from observations import geometry

    group = case.recording
    geo = geometry(group)
    target = root / 'review/dataset_targets.json'
    import json
    meta = json.loads(target.read_text())
    used = {0: {}, 1: {}}
    from recordings.export_selection import full_rows
    for row in full_rows(root):
        by_time = used[row['side']]
        t = row['sync_index']
        by_time[t] = by_time.get(t, 0) + 1
    suspects = {}
    decisions = []
    for side, hand in case.indexed(case.hands):
        ts = np.array(sorted(used[side]), dtype=int)
        with np.load(root/'geometry_input'/group/'tracks'/(hand+'.npz')) as track:
            ix = np.searchsorted(track['pair_indices'], ts)
            np.testing.assert_array_equal(track['pair_indices'][ix], ts)
            track_mounts = track['predicted24'][ix, 4:]
            joints, mounts = corrected_final(track, fit, selected if side else {})
            final_flags, _ = events(signed_flex(joints[ix].astype(float), True))
            residual = np.linalg.norm(mounts[ix]-track['target24'][ix, 4:], axis=-1)*1000
            residual[~track['marker_valid'][ix, 4:]] = np.nan
        obs = root/'legacy_stages/direction_acceptance_20261119'/group/(hand+'_observations.npz')
        with np.load(obs) as z:
            np.testing.assert_array_equal(z['camera_ids'], np.arange(4))
            idx = np.searchsorted(z['times'], ts)
            np.testing.assert_array_equal(z['times'][idx], ts)
            sdk = signed_flex(z['sdk'][idx].astype(float), bool(side))
            upstream = [(events(signed_flex(z[k][idx].astype(float), bool(side))), z[k+'_px'][idx])
                        for k in ('soft','wide')]
            dots = z['dots'][idx]
            work, held, counts = (z[key][idx] for key in ('work_mask', 'held_mask', 'visible_views'))
            pixel_error = errors(geo, side, mounts[ix], dots).reshape(-1, 4, 5, 4)
            before = errors(geo, side, track_mounts, dots).reshape(pixel_error.shape)
            write_holdout(out / f'{hand}_gate_final.csv', 'final', ts, side, range(5), counts, held, before, pixel_error)
            pixel_error = np.where(work[..., None], pixel_error, np.nan).reshape(-1, 4, 20)
        failed = {(r['digit'], r['joint']) for r in meta[hand]['failed_19']}
        issues = {}
        for f, digit in enumerate(DIGITS):
            sl = slice(4*f, 4*f+4)
            for j, joint in enumerate((*JOINTS[f], 'zig')):
                if (digit,joint) not in failed:
                    continue
                for i in np.flatnonzero(final_flags[:,f,j]):
                    t = int(ts[i])
                    evidence = pixel_error[i,:,sl]
                    clean = np.isfinite(evidence)
                    n = int(clean.sum())
                    views = int(clean.any(1).sum())
                    px = float(np.median(evidence[clean])) if n else np.nan
                    state = sdk_state(sdk[i,f], j)
                    before = next((px0[i,f] for (flags,valid),px0 in upstream
                                   if valid[i,f,j] and not flags[i,f,j] and np.isfinite(px0[i,f])), np.nan)
                    optical = final_optical_state(state, n, views, px, before)
                    actual = residual[i,sl]
                    actual = actual[np.isfinite(actual)]
                    maximum = float(actual.max()) if len(actual) else np.nan
                    retain, why = anatomy_decision(state,optical,len(actual),maximum)
                    if counts[i, f] < 2 and state != 'supports':
                        retain, why = False, 'insufficient_views_sdk_' + state
                    item = dict(sync_index=t, side=side, trigger_item=digit+'_'+joint, sdk_state=state,
                                optical_state=optical, spot_px=float(px) if n else None, clear_spots=n,
                                working_views=views, upstream_px=float(before) if np.isfinite(before) else None,
                                measured_markers=len(actual), max_residual_mm=maximum if len(actual) else None,
                                disposition='retained' if retain else 'rejected', reason=why)
                    decisions.append(item)
                    if not retain:
                        issues.setdefault(t,[]).append(item)
        suspects[hand] = [dict(sync=t, items=[i['trigger_item'] for i in items], decisions=items,
                               exported_views=used[side][t]) for t,items in sorted(issues.items())]
    observed = root / 'legacy_stages/direction_acceptance_20261119' / group
    fast = root / 'legacy_stages/joint_motion_20261119' / group / 'gate_optics'
    parts = [*sorted(fast.glob('*_fast.csv')), *sorted(observed.glob('*_gate_observed.csv')),
             *sorted(out.glob('*_gate_final.csv'))]
    with (out / f'gate_holdout_spots_{group}.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=AUDIT_FIELDS)
        writer.writeheader()
        for part in parts:
            with part.open() as source:
                writer.writerows(csv.DictReader(source))
    write_json(out / 'gate_counts.json', {p.stem: json.loads(p.with_suffix('.json').read_text()) for p in parts})
    fields = ['sync_index','side','trigger_item','sdk_state','optical_state','spot_px','clear_spots',
              'working_views','upstream_px','measured_markers','max_residual_mm','disposition','reason']
    with (out/'anatomy_decisions.csv').open('w') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(decisions)
    write_json(out/'unsupported_exposures.json', dict(dataset_review_sha256=digest(target),
               rule='same-exposure SDK and clear working-camera observations', hands=suspects))
