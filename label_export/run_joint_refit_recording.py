#!/usr/bin/env python3
"""Per-recording joint refit: calibrate shape and attachments on this recording, then fit and export every frame.

Runs only when an optimization config enables joint_refit. Each recording gets its own calibration; nothing is reused
from another recording. A hand that was not recorded is skipped.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'label_export/pipeline/calibration'
CODE = ROOT / 'label_export/joint_refit'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ['dataset', 'alignment', 'aligned21', 'baseline', 'nokov', 'placement', 'output']:
        ap.add_argument('--' + name, type=Path, required=True)
    ap.add_argument('--sync-range', nargs=2, type=int)
    ap.add_argument('--sample-stride', type=int, default=8)
    ap.add_argument('--joint-limit-weight', type=float, default=0.)
    ap.add_argument('--min-markers-per-finger', type=int, choices=range(5), default=0)
    ap.add_argument('--sdk-marker-gaps', action='store_true',
                    help='use per-recording SDK offsets when exactly one of a finger\'s four measured markers is missing')
    ap.add_argument('--dorsal-ring-attachment', action='store_true')
    ap.add_argument('--bounded-articulation', action='store_true')
    ap.add_argument('--preserve-visible-contours', action='store_true')
    ap.add_argument('--temporal-articulation', action='store_true',
                    help='refit finger angles over contiguous NOKOV measurements with fixed wrist and shape')
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    ap.add_argument('--resume', action='store_true', help='reuse stages whose output already exists')
    ap.add_argument('--workers', type=int, default=min(16, os.cpu_count() or 4), help='CPU processes for video stages')
    ap.add_argument('--stop-after-dense-align', action='store_true', help='Return aligned observations to the internal seed caller')
    ap.add_argument('--index-contour-frames', action='store_true')
    a = ap.parse_args()
    if a.preserve_visible_contours and not a.bounded_articulation:
        ap.error('preserve-visible-contours requires bounded-articulation')
    if a.temporal_articulation and not a.bounded_articulation:
        ap.error('temporal-articulation requires bounded-articulation')
    if a.sample_stride < 1:
        ap.error('sample-stride must be positive')
    if not np.isfinite(a.joint_limit_weight) or a.joint_limit_weight < 0:
        ap.error('joint-limit-weight must be finite and nonnegative')
    if a.output.exists() and not a.resume:
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True, exist_ok=a.resume)
    fit = a.baseline / 'mano_fit_full_cam01'
    present = [h for side, h in enumerate(['left', 'right']) if (fit / f'track_{side}.npz').is_file()]
    if not present:
        raise RuntimeError('baseline fit has no hand track')
    context = dict(dataset=str(a.dataset.resolve()), alignment=str(a.alignment.resolve()), aligned21=str(a.aligned21.resolve()),
                   baseline_fit=str(fit.resolve()), placement=str(a.placement.resolve()), holdout=[10 ** 9, 10 ** 9 + 1],
                   device=a.device)
    if a.sync_range is not None:
        context['sync_range'] = a.sync_range
    options = {k: v for k, v in dict(joint_limit_weight=a.joint_limit_weight,
               min_markers_per_finger=a.min_markers_per_finger, sdk_marker_gaps=a.sdk_marker_gaps,
               dorsal_ring_attachment=a.dorsal_ring_attachment, bounded_articulation=a.bounded_articulation,
               preserve_visible_contours=a.preserve_visible_contours, temporal_articulation=a.temporal_articulation).items() if v}
    context_path = a.output / 'context.json'
    if a.resume and context_path.is_file():
        saved = json.loads(context_path.read_text())
        if saved.get('fit_options', {}) != options or saved.get('sync_range') != a.sync_range:
            ap.error('The requested fit options or sync range differ from this output. Use a new --output.')
    if options:
        context['fit_options'] = options
    (a.output / 'context.json').write_text(json.dumps(context, indent=2) + '\n')
    env = dict(os.environ, PYTHONNOUSERSITE='1'); env.pop('PYTHONPATH', None)
    if env.get('EGO_DETERMINISTIC_CONTOUR') == '1':
        env['PYTHONPATH'] = env['EGO_DETERMINISTIC_SITE']
    commands = []

    def run(name, script, *args, clean='output'):
        # A stage counts as finished only after it exits 0 (logs/<name>.done). On --resume an unfinished stage's
        # partial output is removed first, because the stage tools refuse to write into an existing directory.
        command = [sys.executable, '-B', str(script), *map(str, args)]
        row = dict(stage=name, command=command, returncode=None); commands.append(row)
        marker = a.output / 'logs' / f'{name}.done'
        if a.resume and marker.is_file():
            row['returncode'] = 0; row['resumed'] = True; print(f'[{name}] finished earlier, skipped', flush=True); return
        print(f'[{name}] running, log: {a.output / "logs" / (name + ".log")}', flush=True); start = time.monotonic()
        if clean == 'output':
            clean = Path(command[command.index('--output') + 1]) if '--output' in command else None
        if clean is not None and Path(clean).exists():
            target = Path(clean).resolve()
            if a.output.resolve() not in target.parents: raise RuntimeError(f'refusing to remove {target} outside {a.output}')
            shutil.rmtree(target)
        (a.output / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
        with (a.output / 'logs' / f'{name}.log').open('w') as log:
            row['returncode'] = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        if env.get('EGO_DETERMINISTIC_CONTOUR') == '1':
            row['elapsed_s'] = time.monotonic() - start
        (a.output / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
        if row['returncode']:
            raise RuntimeError(f'{name} failed; see {a.output / "logs" / (name + ".log")}')
        marker.write_text('ok\n'); print(f'[{name}] done in {time.monotonic() - start:.0f} s', flush=True)

    (a.output / 'logs').mkdir(exist_ok=a.resume)
    bridge = a.output / 'baseline_bridge'; bridge.mkdir(exist_ok=a.resume)
    names = ['WristM', 'WristIn', 'WristOut', 'HandOffset'] + [f'Finger{f}{j}' for f in ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky'] for j in range(1, 5)]
    for side, hand in enumerate(['left', 'right']):
        src = fit / f'track_{side}.npz'
        if not src.is_file(): continue
        z = np.load(src)
        np.savez_compressed(bridge / f'{hand}_pilot.npz', **{k: z[k] for k in z.files}, target24=z['observation_points'], marker_names=np.asarray(names), calibration_mask=np.zeros(len(z['pair_indices']), bool))
    run('skeleton', TOOLS / 'nokov_skeleton_audit/analyze.py', '--context', a.output / 'context.json', '--output', a.output / 'skeleton')
    run('prepare', TOOLS / 'keyframe_calibration/prepare_source.py', '--context', a.output / 'context.json', '--output', a.output / 'source', '--sample-stride', a.sample_stride)
    # Contours only for the calibration sample (the frames keyframe selection can use), in parallel.
    run('contours', CODE / 'contours_parallel.py', '--context', a.output / 'context.json', '--source', bridge, '--sample', a.output / 'source', '--output', a.output / 'contours', '--workers', a.workers, *(['--index-contour-frames'] if a.index_contour_frames else []))
    run('select', TOOLS / 'keyframe_calibration/select_keyframes.py', '--context', a.output / 'context.json', '--audit', a.output / 'contours', '--source', a.output / 'source', '--output', a.output / 'selection')
    run('calibrate', TOOLS / 'keyframe_calibration/calibrate.py', '--context', a.output / 'context.json', '--source', a.output / 'source', '--selection', a.output / 'selection/selection.json', '--output', a.output / 'calibration')
    run('shape', TOOLS / 'full_silhouette/fit_shape.py', '--context', a.output / 'context.json', '--selection', a.output / 'selection/selection.json', '--source', a.output / 'calibration', '--output', a.output / 'shape')
    run('attachments', CODE / 'symmetrize_attachments.py', '--source', a.output / 'shape', '--output', a.output / 'attachments')
    run('align', CODE / 'image_alignment.py', '--context', a.output / 'context.json', '--selection', a.output / 'selection/selection.json', '--source', a.output / 'attachments', '--skeleton', a.output / 'skeleton/aligned_skeleton.npz', '--output', a.output / 'aligned', '--workers', a.workers)
    joint_args = ['--joint-limit-weight', a.joint_limit_weight] if a.joint_limit_weight else []
    aligned = a.output / 'aligned'
    if a.dorsal_ring_attachment:
        run('dorsal_ring_attachment', CODE / 'dorsal_ring_attachment.py', '--source', aligned,
            '--calibration', a.output / 'calibration', '--output', a.output / 'dorsal_ring')
        aligned = a.output / 'dorsal_ring'
    run('fit', CODE / 'fit.py', '--context', a.output / 'context.json', '--selection', a.output / 'selection/selection.json', '--source', aligned, '--skeleton', a.output / 'skeleton/aligned_skeleton.npz', '--hands', *present, '--output', a.output / 'fit',
        # same settings as the validated joint_refit_v4/v5 run (scripts/run_joint_refit_labels.sh)
        '--anat-weight', .01, '--normal-min', -.002, '--final-silhouette', '--root-offset', 'free', '--wrist-marker-weight', 0, *joint_args)
    run('dense_source', CODE / 'build_dense_source.py', '--context', a.output / 'context.json', '--calibrated', a.output / 'fit/final', '--skeleton', a.output / 'skeleton/aligned_skeleton.npz', '--output', a.output / 'dense/source')
    run('dense_align', CODE / 'image_alignment.py', '--context', a.output / 'context.json', '--selection', a.output / 'selection/selection.json', '--source', a.output / 'dense/source', '--skeleton', a.output / 'skeleton/aligned_skeleton.npz', '--output', a.output / 'dense/aligned', '--workers', a.workers)
    if a.stop_after_dense_align:
        return
    dense_args = list(joint_args)
    if a.min_markers_per_finger:
        dense_args += ['--min-markers-per-finger', a.min_markers_per_finger]
    if a.sdk_marker_gaps:
        profile = a.output / 'sdk_marker_gaps'
        run('sdk_marker_gaps', CODE / 'sdk_marker_gaps.py', '--context', a.output / 'context.json',
            '--skeleton', a.output / 'skeleton/aligned_skeleton.npz', '--selection', a.output / 'selection/selection.json',
            '--calibrated', a.output / 'fit/final', '--output', profile)
        dense_args += ['--sdk-marker-gaps', profile / 'marker_gaps.npz']
    final_fit = a.output / 'dense/fit'
    marker_fit = a.output / 'dense/marker_fit' if a.bounded_articulation else final_fit
    run('dense_fit', CODE / 'dense_drive.py', '--selection', a.output / 'selection/selection.json', '--source', a.output / 'dense/aligned', '--output', marker_fit, *dense_args)
    if a.bounded_articulation:
        bounded_fit = a.output / 'dense/bounded' if a.preserve_visible_contours or a.temporal_articulation else final_fit
        motion_source = bounded_fit
        run('bounded_articulation', CODE / 'bounded_articulation.py', '--selection', a.output / 'selection/selection.json',
            '--source', marker_fit / 'final', '--calibrated', a.output / 'fit/final',
            '--skeleton', a.output / 'skeleton/aligned_skeleton.npz', '--device', a.device,
            '--recover-empty-recording', '--output', bounded_fit)
        if a.preserve_visible_contours:
            motion_source = a.output / 'dense/contour_fit' if a.temporal_articulation else final_fit
            run('visible_contours', CODE / 'preserve_visible_contours.py', '--selection', a.output / 'selection/selection.json',
                '--source', bounded_fit / 'final', '--calibrated', a.output / 'fit/final',
                '--skeleton', a.output / 'skeleton/aligned_skeleton.npz', '--output', motion_source)
        if a.temporal_articulation:
            run('temporal_articulation', CODE / 'temporal_articulation.py', '--source', motion_source / 'final',
                '--report', motion_source / 'summary.json', '--reference', marker_fit / 'final',
                '--calibrated', a.output / 'fit/final', '--skeleton', a.output / 'skeleton/aligned_skeleton.npz',
                '--hands', *present, '--device', a.device, '--output', final_fit / 'final',
                '--recording-summary', final_fit / 'summary.json')
    run('export', CODE / 'export.py', '--context', a.output / 'context.json', '--source', a.output / 'dense/fit/final', clean=a.output / 'dense/fit/final/export')
    run('verify', CODE / 'verify_export.py', '--result', a.output / 'dense/fit/final', clean=None)
    print(json.dumps(dict(output=str(a.output), hands=present, labels=str(a.output / 'dense/fit/final/export/merged'))), flush=True)


if __name__ == '__main__':
    main()
