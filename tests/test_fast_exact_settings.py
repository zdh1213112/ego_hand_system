import json
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'label_export/pipeline'))
from determinism.fast_exact import resolve, environment


def test_public_profile_and_independent_switches():
    cfg = lambda name: json.loads((ROOT/'configs'/name).read_text())
    base = cfg('native_nokov_v4_det.json')
    assert cfg('native_nokov_v4_det_fast.json') == {**base, 'fast_exact_pipeline': True}
    assert environment(resolve(base))['EGO_FAST_WORKER_COUNT'] == '2'
    resolved = resolve(dict(fast_exact_pipeline=True, fast_exact={'parallel_hands':False, 'worker_count':3}))
    assert resolve(resolved) == resolved
    assert not resolve(resolved, dual_hand=False)['fast_exact_pipeline']
    env = environment(resolved)
    assert env['EGO_FAST_PARALLEL_HANDS'] == '0' and env['EGO_FAST_WORKER_COUNT'] == '3'
    assert env['EGO_FAST_LOCAL_CONTOURS'] == env['EGO_FAST_IMAGE_ALIGNMENT'] == '1'
    assert not resolve({'fast_exact': {'workers':True}})['fast_exact']['workers']


@pytest.mark.parametrize('bad', [{'fast_exact_pipeline':1}, {'fast_exact':{'workers':0}},
                                 {'fast_exact':{'worker_count':0}}, {'fast_exact':{'anything':True}}])
def test_invalid_switches(bad):
    with pytest.raises(ValueError):
        resolve(bad)


def test_public_fast_profile_records_and_passes_resolved_switches(tmp_path, monkeypatch):
    from unittest.mock import patch
    import yaml
    from test_signed_label_export import paired, public_cli

    root = paired(tmp_path, ['left', 'right'])
    observations = tmp_path / 'observations.npz'
    observations.touch()
    out = tmp_path / 'labels'
    with patch('signed_label_export.subprocess.run') as launch:
        public_cli(monkeypatch, root, out, '--wilor-observations', observations,
                   '--optimization-config', ROOT/'configs/native_nokov_v4_det_fast.json')
    settings = json.loads((out/'settings.json').read_text())
    recording = yaml.safe_load((out/'recording.yaml').read_text())
    assert settings['fast_exact_pipeline'] and settings['effective_parameters']['fast_exact_pipeline']
    assert recording['fast_exact'] == settings['fast_exact'] == settings['effective_parameters']['fast_exact']
    for call in launch.call_args_list:
        env = call.kwargs['env']
        assert env['EGO_FAST_PARALLEL_HANDS'] == env['EGO_FAST_IMAGE_ALIGNMENT'] == '1'
        assert env['NVIDIA_TF32_OVERRIDE'] == '0'


def test_contour_mask_archive_requires_explicit_option():
    default = resolve({'fast_exact_pipeline': True})
    assert 'contour_mask_archive' not in default['fast_exact']
    assert environment(default)['EGO_FAST_CONTOUR_MASK_ARCHIVE'] == '0'
    config = {'fast_exact_pipeline': True, 'fast_exact': {'contour_mask_archive': True}}
    assert environment(resolve(config))['EGO_FAST_CONTOUR_MASK_ARCHIVE'] == '1'
    assert environment(resolve(config, dual_hand=False))['EGO_FAST_CONTOUR_MASK_ARCHIVE'] == '0'
    assert resolve(resolve(config)) == resolve(config)


def test_dense_mask_inputs_is_opt_in():
    assert 'dense_mask_inputs' not in resolve({'fast_exact_pipeline':True})['fast_exact']
    config={'fast_exact_pipeline':True,'fast_exact':{'dense_mask_inputs':True}}
    assert resolve(config)['fast_exact']['dense_mask_inputs']
    assert 'dense_mask_inputs' not in resolve(config,dual_hand=False)['fast_exact']
