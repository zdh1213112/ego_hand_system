"""Lossless transfer and the existing native temporal and spatial alignments."""
import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from .geometry import EGO
from .signed import write_json
from ego_data.calibration_sampling import INSUFFICIENT_OBSERVATIONS, sampling_budgets
from export_ego_nokov_labels import raw_links

def recording_files(group):
    ego, = (p for p in group.glob('EGO*') if p.is_dir())
    archives = list((ego/'part0001').glob('*.mcap'))
    if len(archives) > 1 or (ego/'part0002').exists():
        raise ValueError(f'需要单分段 EGO 录制 {ego}')
    if archives:
        return archives
    files, imu = raw_links(ego)
    return [*files.values(), imu]


def run_calibration(script, dataset, output, frame_count, attempts, *args):
    limits = sampling_budgets(frame_count)
    for limit in limits:
        stride = max(1, frame_count // limit)
        print(f'[calibration] {script}: frame budget {limit}, stride {stride}', flush=True)
        # Synchronization shares the initial alignment directory. Publish only the
        # calibrator's files, and only after the child finishes an entire attempt.
        with TemporaryDirectory(dir=output.parent, prefix='.calibration-') as tmp:
            result = Path(tmp) / 'result'
            command = [sys.executable, '-B', str(EGO/'scripts'/script), '--dataset', str(dataset),
                       *map(str, args), '--max-calibration-frames', str(limit), '--output', str(result)]
            child = subprocess.run(command)
            attempts.append(dict(max_calibration_frames=limit, frame_stride=stride,
                                 sampled_frames=len(range(0, frame_count, stride)), exit_code=child.returncode))
            if child.returncode == INSUFFICIENT_OBSERVATIONS and limit != limits[-1]:
                print('[calibration] Insufficient observations; retrying with denser sampling.', flush=True)
                continue
            if child.returncode in (0, 2, INSUFFICIENT_OBSERVATIONS) and result.is_dir():
                output.mkdir(exist_ok=True)
                for artifact in result.iterdir():
                    artifact.replace(output / artifact.name)
            child.check_returncode()
            return


def run(no,cfg,out):
    def call(program,*args):
        subprocess.run([sys.executable,'-B',str(program),*map(str,args)],check=True)
    src=Path(cfg['raw_group']);converted=out/'converted';data=out/'native'
    if no==1:
        if not list(src.glob('EGO*/part0001/*.mcap')):
            files=recording_files(src)
            converted.mkdir(exist_ok=True,parents=True)
            for pattern in ('EGO*','session*'):
                source,=(p for p in src.glob(pattern) if p.is_dir())
                target=converted/source.name
                if not target.exists():target.symlink_to(source.resolve(),target_is_directory=True)
                if not target.samefile(source):raise ValueError(target)
            note=converted/'conversion.json'
            write_json(note,dict(format='native_mp4',files=[str(p.resolve()) for p in files]))
            return [note]
        call(Path(__file__).with_name('convert.py'),'--group',src,'--output',converted)
        return [converted/'conversion.json']
    ego,=converted.glob('EGO*');session,=converted.glob('session*')
    nokov=session/'nokov';processed=data/'processed';normalized=processed/'ego/normalized_multiview'
    sync=processed/'alignment/synchronization';align=processed/'alignment'
    if no==2:
        dest=processed/'ego_input';dest.mkdir(parents=True,exist_ok=True)
        for name,source in raw_links(ego)[0].items():
            link=dest/name
            if not link.exists():link.symlink_to(source.resolve(strict=True))
        call(EGO/'scripts/normalize_orbbec_ego4_session.py','--session',dest,'--output',normalized)
        imu,=ego.glob('part0001/*_imu_part0001.csv')
        from label_export_settings import resolve_sync_mode
        mode=resolve_sync_mode(cfg)
        optical=['--sync-mode',mode,'--optical-dataset',normalized,'--seed-alignment',cfg['initial_alignment']] if mode!='imu_gyro' else []
        call(Path(__file__).with_name('synchronize.py'),'--ego-imu-csv',imu,'--nokov-csv',nokov/'nokov_rigid_bodies.csv','--rigid-body','orbbec_ego4','--nokov-time-field','device_timestamp_raw','--nokov-time-scale','0.001','--output-dir',sync,'--no-plot',*optical)
        outputs = [normalized/'multiview_frames.csv', sync/'imu_nokov_sync.json']
        if mode == 'auto_fallback':
            from .synchronize import SYNC_SELECTION
            outputs.append(sync / SYNC_SELECTION)
        return outputs
    if no==3:
        with (normalized/'multiview_frames.csv').open(newline='') as stream:
            frame_count = sum(1 for _ in csv.DictReader(stream))
        audit = data/'calibration_sampling.json'
        attempts = {'initial': [], 'fourview': []}
        fourview = data/'fourview_alignment'
        try:
            run_calibration('align_native_dual_nokov.py', normalized, align, frame_count, attempts['initial'],
                            '--nokov', nokov, '--sync', sync/'imu_nokov_sync.json',
                            '--seed-alignment', cfg['initial_alignment'])
            run_calibration('native_fourview_alignment.py', normalized, fourview, frame_count, attempts['fourview'],
                            '--aligned-nokov', align/'aligned_nokov21.npz', '--seed-alignment', align/'dual_alignment.json')
        finally:
            write_json(audit, attempts)
        return [fourview/'fourview_alignment.json', fourview/'aligned_nokov21.npz', audit]
    raise ValueError('原始重拟合阶段须先通过 005 回归验收。')
