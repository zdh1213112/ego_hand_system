"""Resolve the signed export configuration and fingerprint the code and assets actually used."""
import copy
import hashlib
import json
import math
from pathlib import Path

import yaml


def workspace_path(repo, value):
    """Resolve a workspace asset, including a renamed ego_hand_system checkout."""
    path = Path(value).expanduser()
    if path.parts[:1] == ("ego_hand_system",):
        return repo.joinpath(*path.parts[1:])
    return repo.parent / path


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def merge(base, overrides, prefix=''):
    result = copy.deepcopy(base)
    changes = {}
    if not isinstance(overrides, dict):
        raise ValueError(f'{prefix} expects a JSON object')
    for key, value in overrides.items():
        path = f'{prefix}.{key}' if prefix else key
        if key not in base:
            raise ValueError(f'Unknown configuration field {path}')
        old = base[key]
        if isinstance(old, dict):
            result[key], nested = merge(old, value, path)
            changes.update(nested)
            continue
        def typed(a,b):
            if type(a) is float:
                return type(b) in (int,float) and math.isfinite(b)
            if isinstance(a,list):
                return isinstance(b,list) and len(b)==len(a) and all(typed(x,y) for x,y in zip(a,b))
            return type(a) is type(b)
        if not typed(old,value):
            raise ValueError(f'Invalid type or dimensions for {path}')
        if old!=value:
            changes[path] = {'signed':old,'effective':value}
        result[key]=value
    return result, changes


def resolve_sync_mode(config, default="imu_gyro"):
    nested = config.get("parameters", {})
    mode = config.get("sync_mode", nested.get("sync_mode", default))
    if mode not in ("imu_gyro", "imu_accel_optical", "auto_fallback") or nested.get("sync_mode", mode) != mode:
        raise ValueError("Unknown or conflicting sync_mode")
    return mode


def recording_sync_mode(requested, recording_overrides):
    """Apply a signed recording lock only when automatic selection was requested."""
    if requested == "auto_fallback" and "sync_mode" in recording_overrides:
        return resolve_sync_mode(recording_overrides)
    return requested


def provenance(repo, cfg, name, hands, weights, observation, seed, placement, single, deterministic_contour=None, physical_gate=False, prior_config=None):
    pipe=repo/'label_export/pipeline'
    default_path=pipe/'defaults.yaml'
    defaults=yaml.safe_load(default_path.read_text())
    baseline=json.loads((pipe/'assets/signed_cli_profile.json').read_text())
    raw={k:v for k,v in cfg.items() if k!='overrides'}
    _, changes=merge(baseline['label_pipeline'],raw,'label_pipeline')
    overrides=cfg.get('overrides',{})
    if not isinstance(overrides,dict) or set(overrides)-{'parameters','single_hand','runtime'}:
        raise ValueError('overrides accepts parameters, single_hand, and runtime')
    from recordings import mcp_auto_select, mcp_settings, wrist_stability
    selection = dict(prior_config or {}, id=name, parameters=overrides.get("parameters", {}))
    from recordings.hands import pipeline
    single_policy = pipeline(selection)
    full_fit = len(hands) == 2 or single_policy == "unified_v4"
    mcp_mode = mcp_settings.mode(selection)
    if len(hands) == 1 and mcp_mode != "fixed":
        raise ValueError("Automatic MCP calibration requires the dual-hand pipeline")
    per_rec=defaults.get('legacy_recording_overrides',{}).get(name,{})
    effective,_=merge(defaults,per_rec)
    editable={k:v for k,v in effective.items() if k not in ('fit_method','gate_holdout_policy','wilor_gate','optical_holdout_camera','holdout_in_image_alignment','batched_window_fit','legacy_recording_overrides','native_tool_roots','training_mano_directory','holdout_by_time')}
    params,delta=merge(editable,overrides.get('parameters',{}),'parameters')
    if deterministic_contour is not None:
        if type(deterministic_contour) is not bool:
            raise ValueError('deterministic_contour must be boolean')
        if 'deterministic_contour' in overrides.get('parameters', {}) and params['deterministic_contour'] != deterministic_contour:
            raise ValueError('Conflicting deterministic_contour settings')
        params['deterministic_contour'] = deterministic_contour
        if effective['deterministic_contour'] != deterministic_contour:
            delta['parameters.deterministic_contour'] = {
                'signed': effective['deterministic_contour'], 'effective': deterministic_contour}
    from recordings import pose_settings
    prior = pose_settings.resolve({**(prior_config or {}), "parameters": overrides.get("parameters", {})}, params)
    for key, value in prior.items():
        if value != effective[key]:
            delta[f"parameters.{key}"] = {"signed": effective[key], "effective": value}
    requested_sync = resolve_sync_mode(
        {**(prior_config or {}), "parameters": overrides.get("parameters", {})}, defaults["sync_mode"]
    )
    sync_mode = recording_sync_mode(requested_sync, per_rec)
    if sync_mode != effective["sync_mode"]:
        delta["parameters.sync_mode"] = {"signed":effective["sync_mode"], "effective":sync_mode}
    params["sync_mode"] = sync_mode
    params["single_hand_pipeline"] = single_policy
    params["present_hands"] = list(hands)
    params["mcp_out_mode"] = mcp_mode
    params["mcp_out_mm"] = mcp_settings.amounts(selection, defaults)
    # The production profile sets both switches. Older profiles omit them to replay their signed settings.
    recovery = wrist_stability.resolve(selection).get(wrist_stability.OPTION, False)
    auto = mcp_auto_select.enabled(selection)
    auto_policy = mcp_auto_select.policy_mode(selection)
    if auto_policy != mcp_auto_select.LEGACY:
        if not auto:
            raise ValueError(f"{mcp_auto_select.POLICY_OPTION} requires {mcp_auto_select.OPTION}")
        params[mcp_auto_select.POLICY_OPTION] = auto_policy
        delta[f"parameters.{mcp_auto_select.POLICY_OPTION}"] = {
            "signed": mcp_auto_select.LEGACY, "effective": auto_policy}
    for key, value in ((wrist_stability.OPTION, recovery), (mcp_auto_select.OPTION, auto)):
        params[key] = value
        if value != effective[key]:
            delta[f"parameters.{key}"] = {"signed": effective[key], "effective": value}
    if auto:
        if not full_fit or mcp_mode != "fixed":
            raise ValueError("mcp_auto_select_on_alert requires unified v4 with fixed MCP mode")
        standard = mcp_auto_select.default_amounts(auto_policy)
        requested_mm = selection["parameters"].get("mcp_out_mm", {})
        if any(mm != standard[hand] for hand, mm in requested_mm.items()):
            raise ValueError("MCP offsets conflict with the selected automatic policy defaults")
        params["mcp_out_mm"] = standard
    if mcp_mode != "fixed" or auto:
        if mcp_mode != "fixed":
            delta["parameters.mcp_out_mode"] = {"signed": "fixed", "effective": mcp_mode}
        for hand, amount in params["mcp_out_mm"].items():
            fixed = effective["mcp_out_mm"][hand]
            if amount != fixed:
                delta[f"parameters.mcp_out_mm.{hand}"] = {"signed": fixed, "effective": amount}
    params.update(prior)
    changes.update(delta)
    effective.update(params)
    signed_single=baseline['single_hand_config']
    actual=json.loads(single.read_text())['joint_refit']
    temporal,sd=merge(signed_single,actual,'single_hand')
    changes.update(sd)
    temporal,sd=merge(temporal,overrides.get('single_hand',{}),'single_hand')
    changes.update(sd)
    runtime,rd=merge(baseline['runtime'],overrides.get('runtime',{}),'runtime')
    changes.update(rd)
    if not full_fit and overrides.get('parameters'):
        raise ValueError('Use overrides.single_hand for a single-hand fit')
    if full_fit and overrides.get('single_hand'):
        raise ValueError('single_hand overrides do not apply to a two-hand recording')
    if not 0 < params['train_ratio'] < 1 or not 1 <= params['v4']['optics']['min_views'] <= 4:
        raise ValueError('Invalid training ratio or optical camera count')
    numeric=params['v4']['fit']; opt=params['v4']['optics']
    if min(numeric['batch_size'],numeric['finite_difference_deg'],opt['workers'],opt['denominator_floor'])<=0:
        raise ValueError('Batch size, finite difference, worker count and denominator floor must be positive')
    if min(runtime.values())<=0:
        raise ValueError('Runtime parameters must be positive')
    manifests={}
    roots=[repo/'label_export', repo/'inference', repo/'scripts', repo/'third_party/MANO']
    for entry in defaults['native_tool_roots']:
        base = workspace_path(repo, entry)
        if base == repo / 'output/dependencies/nvdiffrast_runtime':
            continue
        if not any(root == base or root in base.parents for root in roots):
            roots.append(base)
    for base in roots:
        for path in ([base] if base.is_file() else sorted(base.rglob('*'))):
            if path.suffix in ('.py','.cpp','.sh') and path.is_file() and not path.is_symlink():
                manifests[str(path.relative_to(repo.parent))]=sha(path)
    payload=json.dumps(manifests,sort_keys=True,separators=(',',':')).encode()
    active=full_fit and observation is None and not physical_gate
    model_files={k:dict(path=str(p),sha256=sha(p) if not physical_gate and p.is_file() else None,used=active) for k,p in weights.items()}
    prior_assets = []
    if full_fit and prior["pose_prior"] == "mano_pca":
        prior_assets = [repo / "models/mano/MANO_LEFT.pkl", pipe / "assets/thumb_cmc_reference_poses.npz"]
    return dict(defaults=dict(path=str(default_path),sha256=sha(default_path),values=defaults),
                **({"requested_sync_mode": requested_sync} if sync_mode != requested_sync else {}),
                effective_parameters=effective,single_hand_parameters=temporal,runtime_parameters=runtime,
                signed_parameter_differences=changes,observation_weights=model_files,
                external_observation_sha256=sha(observation) if observation else None,
                asset_sha256={str(p):sha(p) for p in (seed,placement,single,repo/'models/mano/MANO_RIGHT.pkl',*prior_assets)},
                code_sha256=hashlib.sha256(payload).hexdigest(),code_files=manifests)
