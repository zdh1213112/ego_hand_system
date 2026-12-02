import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO/'label_export'))
import render_review_media as media
from stages.fingerprint import digest


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.mark.parametrize('choice',[None,False,True])
def test_deferred_media_public_cli_reaches_recording_and_settings(tmp_path, monkeypatch, choice):
    from test_signed_label_export import public_cli, paired
    source = REPO/'label_export/configs/native_nokov_v4.json'
    profile = json.loads(source.read_text())
    for key in ('single_hand_config', 'marker_placement', 'seed_alignment'):
        profile['label_pipeline'][key] = str(source.parent/profile['label_pipeline'][key])
    if choice is not None:
        profile['review_media_on_demand'] = choice
    config = tmp_path/'options.json'
    write(config, profile)
    output = tmp_path/'output'
    with patch('signed_label_export.subprocess.run', side_effect=RuntimeError('end before fitting')):
        with pytest.raises(RuntimeError, match='end before fitting'):
            public_cli(monkeypatch, paired(tmp_path,['left', 'right']), output, '--optimization-config', config)
    assert json.loads((output/'recording.json').read_text()).get('review_media_on_demand',False) is (choice is True)
    assert json.loads((output/'settings.json').read_text())['effective_parameters'].get('review_media_on_demand',False) is (choice is True)


def test_build_uses_selected_source_is_atomic_and_validates_existing_media(tmp_path,monkeypatch):
    from v4 import export
    run = tmp_path/'run'
    selected = run/'mcp_auto_select/left-1/optimized'
    source = run/'mcp_auto_select/left-1/fitting/legacy/g'
    selected.mkdir(parents=True)
    (run/'optimized').symlink_to(selected, target_is_directory=True)
    write(run/'settings.json', {'effective_parameters': {'mcp_auto_select_on_alert': True}})
    write(selected/'review/mcp_auto_select.json', {'selected_dataset': str(selected), 'selected_source': str(source)})
    write(source/'records/raw_case.json', {'id':'g', 'review_media_on_demand':True})
    plan = source/'review/dataset_preview/media_inputs.json'
    write(plan, {})
    raw = source/'review/dataset_targets.json'
    write(raw, {'review_image_sha256':{'dataset_preview/media_inputs.json':digest(plan)}})
    target = selected/'review/dataset_targets.json'
    write(target, {'review_media':'on_demand', 'source':str(source), 'source_target_sha256':digest(raw)})
    (selected/'index.jsonl').write_text('')
    before = digest(target)
    calls = []
    def verify(root,dataset,*,settings):
        assert root==source and dataset==selected and settings==run/'settings.json'
        calls.append('verify')
    monkeypatch.setattr(export,'main',verify)
    def render(root,cfg,plan,stage,elapsed):
        assert root==source
        stage.mkdir()
        (stage/'camera0_full.mp4').write_bytes(b'raw')
        return {'frames':9}
    monkeypatch.setattr(media,'render_raw',render)
    def failure(*args):
        raise RuntimeError('encoder stopped')
    monkeypatch.setattr(export,'render_video',failure)
    with pytest.raises(RuntimeError, match='encoder stopped'):
        media.generate(run)
    dest = selected/'review/on_demand'
    assert not dest.exists() and not list(dest.parent.glob('.review-media-*'))
    def final(root,dataset,path,accepted,sync_range):
        assert dataset==selected and root==source
        (path/'camera0_full.mp4').write_bytes(b'final')
        return {'frames':9}
    monkeypatch.setattr(export,'render_video',final)
    def viewer(cmd,check):
        assert check and '--standalone' in cmd
        dst=Path(cmd[cmd.index('--output')+1]);dst.mkdir()
        (dst/'index.html').write_text('viewer')
    monkeypatch.setattr(media.subprocess,'run',viewer)
    assert media.generate(run)==dest
    assert media.generate(run)==dest
    assert digest(target)==before
    assert json.loads((dest/'media.json').read_text())['target_sha256']==before
    (dest/'v4/camera0_full.mp4').write_bytes(b'changed')
    with pytest.raises(ValueError,match='Changed review media'):
        media.generate(run)
    assert len(calls)==4
    write(selected/'review/mcp_auto_select.json', {'selected_dataset': str(run/'default'), 'selected_source': str(source)})
    with pytest.raises(ValueError, match='selected MCP candidate'):
        media.generate(run)
