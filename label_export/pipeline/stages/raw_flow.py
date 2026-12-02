"""Orchestrate one private recording and its two user reviews."""
import json
from pathlib import Path
import subprocess
import sys
from .fingerprint import digest
from .signed import write_json
from .geometry import EGO
from recordings.hands import present

STAGE=Path(__file__).with_name('legacy')

def case_file(cfg,root):
    path=root/'records/raw_case.json'
    data=dict(cfg,recording_output=str(root))
    if cfg.get('wilor_gate') == 'sdk_and_optics':
        data['wilor_observations'] = {}
        write_json(path, data)
        return path
    native=Path(cfg['native_wilor'])
    if not native.is_absolute():native=EGO.parent/native
    sources=cfg.get('wilor_observations',{})
    if not sources:
        sources={'native_wilor.npz':str(native),'fast_wilor.npz':str(native)}
    data['wilor_observations']=sources
    write_json(path,data)
    return path

def run_phase(program,case,*args):
    cmd=[sys.executable,'-Bu',str(STAGE/program),str(case),*args]
    logs=case.parent/'subprocess';logs.mkdir(exist_ok=True)
    name=Path(program).stem+'_'+('_'.join(args) or 'review')
    with (logs/(name+'.log')).open('w') as f:
        p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
    if p.returncode:raise RuntimeError(f'{name} 失败，详见 {f.name}')

def contour_outputs(root, cfg):
    contour = root/'legacy_stages/nokov_label_training_20261118'/cfg['id']/'contour'
    if cfg.get('review_media_on_demand'):
        return [contour/'summary.json', *[contour/'final'/f'{hand}_pilot.npz' for hand in present(cfg)]]
    return [contour/'summary.json', contour/'final/export/merged/summary.json']


def run(i,cfg,root):
    from .raw import run as prepare_native
    if i<=3:return prepare_native(i,cfg,root)
    case=case_file(cfg,root);g=cfg['id'];work=root/'legacy_stages'
    def phase(name):run_phase('runner.py',case,name)
    if i==4:
        if cfg.get('wrist_policy')=='adaptive_measured':
            from recordings.seed import execute
        else:
            from .legacy.seed import execute
        import yaml
        params=yaml.safe_load((STAGE.parents[1]/'defaults.yaml').read_text())
        window_args = {'sync_range': cfg['sync_range']} if 'sync_range' in cfg else {}
        execute(root,(EGO.parent/cfg['marker_placement']).resolve(),cfg.get('parameters',{}).get('sample_stride',params['sample_stride']), **window_args)
        phase('dense')
        return contour_outputs(root, cfg)
    if i==5:
        phase('motion');return [work/'joint_motion_20261119'/g/'final/temporal_summary.json',work/'joint_motion_20261119/fast_clips.json']
    if i==6:
        phase('pivot')
        if cfg.get('wrist_policy')=='adaptive_measured' and not cfg.get('reuse_historical_005_wrist'):
            from recordings.wrist_auto import finalize
            return [*finalize(root,cfg),*[work/'tip_pivot_20261119'/g/h/'geometry6_locked.npz' for h in present(cfg)]]
        args=['--reuse-signed-005'] if cfg.get('reuse_historical_005_wrist',False) else []
        run_phase('review.py',case,*args)
        return [root/'review/wrist_targets.json',*[work/'tip_pivot_20261119'/g/h/'geometry6_locked.npz' for h in present(cfg)]]
    if i==7:
        from .legacy.raw_export import setup
        env=setup(case)
        from .legacy.review import verify_wrist
        if not (root/'review/wrist_signoff.json').exists():raise ValueError('等待腕点签收 '+str(root/'review/WRIST_REVIEW.md'))
        accepted=verify_wrist(env)
        data=json.loads(case.read_text());data['wrist_sync']=accepted
        data.pop('wrist_zero_shift_anchors',None)
        from recordings.wrist_stability import GEOMETRY_GUARD, resolve
        if resolve(cfg).get(GEOMETRY_GUARD):
            from recordings.wrist_geometry import reference_events
            for h,event in reference_events(root).items():
                if event['selected_sync']!=accepted.get(h):
                    raise ValueError(f'{h}: wrist geometry decision differs from signed reference')
                if event['action']=='zero_shift':
                    data.setdefault('wrist_zero_shift_anchors',{})[h]=accepted[h]
        write_json(case,data)
        phase('cuff');phase('anatomy')
        return [work/'direction_acceptance_20261119'/g/'distal_anatomy'/(h+'.npz') for h in present(cfg)]
    if i==8:
        from recordings.mcp_settings import mode
        phase('mcp')
        files = [work/'mcp_outward_20261119'/g/'final'/(h+'.npz') for h in present(cfg)]
        policy = mode(cfg)
        if policy != 'fixed':
            files.extend(root/'review'/f'mcp_{policy}_{h}.json' for h in present(cfg))
        return files
    if i==9:
        run_phase('raw_export.py',case,'bundle')
        return [root/'sequence.npz',root/'geometry_input'/g/'decisions/pose_screen.json']
    if i==10:
        run_phase('raw_export.py',case,'export')
        from .raw_release import fingerprint_export
        outputs = [root/'exposure_index.jsonl',root/'geometry_input'/g/'decisions/photo.csv',fingerprint_export(root)]
        if cfg.get('export_frame_selection',{}).get('mode','off') != 'off':
            outputs.extend(root/'records'/p for p in ('full_exposures.jsonl','full_pose_inputs.npz'))
        return outputs
    if i==11:
        from .raw_release import assemble
        assemble(root,g);return [root/'splits.json',root/'summary.json']
    if i==12:
        from .merge_verified import verify_loaders
        from .raw_release import review
        if cfg.get('step12_stratified_check'):
            from recordings.stratified_check import make_manifest
            verify_loaders(root,EGO,validation_manifest=make_manifest(root))
        else:
            verify_loaders(root,EGO)
        review(root,g)
        outputs = [root/'loader_check.json',root/'review/dataset_targets.json']
        if cfg.get('step12_stratified_check'):
            outputs.extend(root/name for name in ('step12_deep_check.jsonl', 'step12_sampling.json',
                                                  'geometry_check.json', 'dataset_profile.json'))
        return outputs

def publish(root):
    review=root/'review';sign_path=review/'dataset_signoff.json'
    if not sign_path.is_file():raise ValueError('等待数据签收 '+str(review/'DATASET_REVIEW.md'))
    sign=json.loads(sign_path.read_text());target=review/'dataset_targets.json'
    if sign.get('approved') is not True or sign.get('sha256')!=digest(target):raise ValueError('数据签收与候选版本不符')
    proof=json.loads(target.read_text())
    for filename,sha in proof.get('review_image_sha256',{}).items():
        if digest(review/filename)!=sha:raise ValueError('签收预览图变化 '+filename)
    for filename,sha in proof['dataset_sha256'].items():
        if digest(root/filename)!=sha:raise ValueError('已签收的候选发生变化 '+filename)
    import csv,os,shutil
    import numpy as np
    from .raw_release import lines
    from .signed import rows
    release=root.parent.parent/'published'/root.name
    release.parent.mkdir(parents=True,exist_ok=True)
    if release.exists():
        if json.loads((release/'release.json').read_text())['target_sha256']!=digest(target):raise FileExistsError(release)
        return
    pending=release.with_name('.'+release.name+'.pending');pending.mkdir(exist_ok=True)
    with (root/'export_sha256.csv').open() as stream:
        for expected,rel in csv.reader(stream):
            if digest(root/rel)!=expected:raise ValueError('样本文件变化 '+rel)
    for name in ('images','labels','sequence.npz','frames.jsonl','rejected.jsonl','splits.json'):
        dest=pending/name
        if not dest.exists():dest.symlink_to(os.path.relpath(root/name,pending))
    rich=pending/'labels_with_glove';rich.mkdir(exist_ok=True)
    for p in sorted((root/'labels_with_glove').glob('*.npy')):
        sample=np.load(p,allow_pickle=True).item();sample['approved_for_training']=True
        np.save(rich/p.name,sample)
    for name in ('index','index_with_glove','train','val'):
        lines(pending/(name+'.jsonl'),(dict(r,approved_for_training=True) for r in rows(root/(name+'.jsonl'))))
    summary=json.loads((root/'summary.json').read_text());summary['approved_for_training']=True
    write_json(pending/'summary.json',summary)
    write_json(pending/'release.json',dict(approved_for_training=True,fit_method='legacy',source=str(root),target_sha256=digest(target),user_signoff_sha256=digest(sign_path)))
    if (root/'dataset_profile.json').is_file():
        profile=json.loads((root/'dataset_profile.json').read_text());profile['dataset_root']=str(release)
        write_json(pending/'dataset_profile.json',profile)
    pending.rename(release)
