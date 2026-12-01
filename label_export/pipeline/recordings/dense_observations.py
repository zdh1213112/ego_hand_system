"""Use real Finger0 observations in the dense solver and verify all exported geometry."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib

import numpy as np

EGO = Path(__file__).resolve().parents[3]
SOLVER = EGO / 'label_export/joint_refit/dense_drive.py'
SHARED = {'faces', 'marker_names', 'geometry_space', 'approved_for_training', 'betas',
          'attachment_faces', 'barycentric', 'attachment_local_offsets_m', 'normal_offsets_m',
          'wrist_local', 'root_anchor_local_m'}


def source_for_solver(source, output):
    dest = output.parent / (output.name + '_observed_root')
    dest.mkdir(exist_ok=True)
    report = {}
    for path in sorted(source.glob('*_pilot.npz')):
        with np.load(path) as data:
            times = data['pair_indices']
            if not len(times):
                raise ValueError(f'{path} has no valid initial poses with a measured root')
            required = ('finger0_target', 'joints', 'vertices', 'hand_pose_pca', 'global_orient', 'translation')
            valid = np.ones(len(times), dtype=bool)
            reasons = {}
            for key in required:
                good = np.isfinite(data[key]).reshape(len(times), -1).all(1)
                reasons[key] = times[~good].tolist()
                valid &= good
            if not valid.any():
                raise ValueError(f'{path} has no valid initial poses with a measured root')
            target = dest / path.name
            if valid.all():
                if not target.exists() or not target.samefile(path):
                    temp = target.with_suffix('.pending.link')
                    temp.unlink(missing_ok=True)
                    temp.symlink_to(os.path.relpath(path, dest))
                    temp.replace(target)
            else:
                arrays = {}
                for key in data:
                    value = data[key]
                    if key not in SHARED and value.ndim and value.shape[0] == len(times):
                        value = value[valid]
                    arrays[key] = value
                temp = target.with_suffix('.pending.npz')
                np.savez_compressed(temp, **arrays)
                temp.replace(target)
            report[path.name] = dict(total=len(times), used=int(valid.sum()), excluded_sync=times[~valid].tolist(), by_field=reasons)
    if not report:
        raise FileNotFoundError(source)
    (dest / 'measured_root.json').write_text(json.dumps(report, indent=2) + '\n')
    return dest


def validate_output(output, hands):
    summary = json.loads((output / 'summary.json').read_text())
    final = output / 'final'
    expected = {f'{hand}_pilot.npz' for hand in hands}
    if set(summary['hands']) != set(hands) or {p.name for p in final.glob('*_pilot.npz')} != expected:
        raise ValueError(f'{output}: expected fitted hands {sorted(hands)}')
    for hand in hands:
        path = final / f'{hand}_pilot.npz'
        with np.load(path, allow_pickle=False) as result:
            times = result['pair_indices']
            if times.ndim != 1 or len(times) != summary['hands'][hand]['kept']:
                raise ValueError(f'{path}: kept frame count disagrees with summary')
            for key in ('joints', 'vertices', 'translation', 'hand_pose_pca', 'global_orient',
                        'predicted24', 'root_anchor_error_mm', 'marker_error_mm'):
                values = result[key]
                if values.shape[:1] != times.shape:
                    raise ValueError(f'{path}: wrong frame count for {key}')
                finite = np.isfinite(values)
                if key == 'marker_error_mm':
                    finite |= ~result['marker_valid']
                valid = finite.all(axis=tuple(range(1, finite.ndim)))
                if not valid.all():
                    raise ValueError(f'{path}: nonfinite {key} at sync {times[~valid][:10].tolist()}')


def archive_output(path):
    if path.exists() or path.is_symlink():
        path.rename(path.with_name(f'{path.name}.incomplete.{time.time_ns()}'))


def reuse_reference(directory, hands):
    reference = directory / 'reference'
    if reference.exists():
        try:
            validate_output(reference, hands)
            return True
        except (KeyError, ValueError, OSError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
            print(f'[dense] Rebuilding {reference}: {exc}', flush=True)
    # Invalidate dependents first so an interrupted rebuild cannot reuse old fits.
    for name in ('bounded', 'contour'):
        archive_output(directory / name)
    return False


def main():
    args = sys.argv[1:]
    source_pos = args.index('--source') + 1
    output = Path(args[args.index('--output') + 1]).resolve()
    source = Path(args[source_pos]).resolve()
    hands = [p.name.removesuffix('_pilot.npz') for p in sorted(source.glob('*_pilot.npz'))]
    # Both entry points export to <output_root>/legacy/<recording>, including single-recording runs.
    batch = next((p.parent.parent for p in output.parents if p.parent.name == 'legacy'), output.parent)
    logs = batch / 'logs'
    logs.mkdir(exist_ok=True)
    with (logs / 'dense_gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        args[source_pos] = str(source_for_solver(source, output))
        with tempfile.TemporaryDirectory(dir=output.parent, prefix='.dense-') as scratch:
            pending = Path(scratch) / output.name
            args[args.index('--output') + 1] = str(pending)
            subprocess.run([sys.executable, '-Bu', str(SOLVER), *args], check=True)
            validate_output(pending, hands)
            archive_output(output)
            pending.rename(output)


if __name__ == '__main__':
    main()
