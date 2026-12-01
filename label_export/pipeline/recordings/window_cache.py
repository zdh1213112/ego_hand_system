"""Reuse the signed full-recording preparation receipts in a private window export."""
import json
from pathlib import Path

from stages.fingerprint import digest

# These are the only shared directories. Later fitting and review outputs are private.
ARTIFACTS = ('converted', 'native/processed', 'native/fourview_alignment', 'native/calibration_sampling.json')


def reuse(source, root, stage, cfg, inputs):
    source = Path(source).resolve(strict=True)
    previous = source / 'fitting/legacy' / cfg['id']
    settings = json.loads((source / 'settings.json').read_text())
    if settings['sync_mode'] != cfg['sync_mode']:
        raise ValueError('Preparation cache synchronization mode differs')
    name = f'step{stage:02}'
    log = previous / 'records' / name / 'run_record.json'
    rec = json.loads(log.read_text())
    upstream = digest(previous / f'records/step{stage-1:02}/run_record.json') if stage > 1 else ''
    if rec['stage'] != name or rec['group'] != cfg['id'] or rec['state'] != 'complete' or rec['upstream'] != upstream:
        raise ValueError(f'Invalid preparation cache receipt for {name}')
    # Auxiliary calibration/model paths may live in another checkout. Raw recordings must match by path.
    def binding(files):
        return sorted((Path(p).name if Path(p).suffix in ('.pkl', '.json') else p, sha) for p, sha in files.items())
    if binding(rec['inputs']['raw_files']) != binding(inputs['raw_files']):
        raise ValueError('Preparation cache input hashes differ')
    repo = Path(__file__).resolve().parents[3]
    code = {p.split('/', 1)[1]: v for p, v in settings['code_files'].items() if '/' in p}
    for p in ('label_export/pipeline/stages/raw.py', 'label_export/pipeline/stages/convert.py',
              'label_export/pipeline/stages/multimodal_sync.py', 'label_export/pipeline/stages/synchronize.py',
              'scripts/align_native_dual_nokov.py', 'scripts/native_fourview_alignment.py',
              'scripts/normalize_orbbec_ego4_session.py', *[p for p in code if p.startswith(('scripts/ego_data/', 'inference/ego_hand_inference/'))]):
        if digest(repo/p) != code.get(p):
            raise ValueError(f'Preparation cache implementation differs: {p}')
    for rel, sha in rec['outputs'].items():
        if not any(rel == d or rel.startswith(d+'/') for d in ARTIFACTS) or digest(previous/rel) != sha:
            raise ValueError(f'Preparation cache artifact mismatch: {rel}')
    # Publish links for each completed step only after verifying its receipt.
    for rel in (ARTIFACTS[:1], ARTIFACTS[1:2], ARTIFACTS[2:])[stage-1]:
        target = root/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        original = (previous/rel).resolve(strict=True)
        if not target.is_symlink():
            target.symlink_to(original, target_is_directory=original.is_dir())
        if not target.samefile(original):
            raise ValueError(f'Conflicting cached path: {target}')
    return [root/rel for rel in rec['outputs']]
