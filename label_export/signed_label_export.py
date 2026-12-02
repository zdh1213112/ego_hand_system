"""Adapt the public recording CLI to the signed per-recording label pipeline."""

import fcntl
import json
import os
from datetime import datetime
from pathlib import Path
import subprocess
import sys

import yaml

REPO = Path(__file__).resolve().parents[1]
PIPE = REPO / "label_export/pipeline"


def run(args, profile, resolve_sources):
    # Annotations can be edited without changing the settings checked on resume.
    profile = {key: value for key, value in profile.items() if key != "_comments"}
    from export_ego_nokov_labels import raw_links
    sys.path[:0] = [str(PIPE), str(PIPE.parent)]
    from export_progress import fitting_status, postfit_status, report_activity
    from export_glove_labels import save as write_json

    from recordings import gate, mcp_auto_select, wrist_stability
    policy = gate.resolve(profile)
    stability = wrist_stability.resolve(profile)
    physical = policy["wilor_gate"] == "sdk_and_optics"
    if physical and args.wilor_observations:
        raise ValueError("sdk_and_optics does not accept --wilor-observations")
    from recordings.export_selection import options as selection_options
    export_options = selection_options(profile)
    media_option = "review_media_on_demand"
    optimization_options = {"parallel_hand_camera_fit", "compact_fit_candidates", media_option}
    for name in sorted(optimization_options):
        enabled = profile.get(name, False)
        if type(enabled) is not bool:
            raise ValueError(f"{name} must be boolean")
        if enabled:
            export_options[name] = True
    cfg = profile["label_pipeline"]
    if (
        set(profile) - set(gate.OPTIONS) - set(wrist_stability.OPTIONS) - optimization_options - {"export_frame_selection", "step12_stratified_check", mcp_auto_select.OPTION, mcp_auto_select.POLICY_OPTION, "single_hand_pipeline", "mcp_out_mode", "sync_mode", "deterministic_contour", "fast_exact_pipeline", "fast_exact", "batched_window_fit", "batched_fit", "pose_prior", "prior_weight"} != {"schema_version", "label_pipeline"}
        or ("deterministic_contour" in profile and type(profile["deterministic_contour"]) is not bool)
        or profile["schema_version"] != 1
        or not isinstance(cfg, dict)
        or (set(cfg) - {"overrides"})
        != {"dual_hand", "single_hand_config", "marker_placement", "observation_weights", "seed_alignment"}
        or cfg["dual_hand"] != "adaptive_wrist_v4"
    ):
        raise ValueError("Invalid signed label export profile")
    if any(v is not None for v in (args.seed_alignment,args.sample_stride,args.workers,args.source_fps)):
        raise ValueError("Set fitting parameters and seed_alignment in the optimization JSON")
    if args.joint or args.observations_only or args.marker_offset_mm or args.device != "cuda":
        raise ValueError("Signed export uses the CUDA fitting pipeline and requires a full label export")
    if (args.resume or args.publish) and not args.output:
        raise ValueError("--resume and --publish require --output")
    ego, nokov, name = resolve_sources(args.recording, args.ego, args.nokov)
    profile_path = args.optimization_config.expanduser().resolve()
    seed = (
        (args.seed_alignment or profile_path.parent / cfg["seed_alignment"]).expanduser().resolve(strict=True)
    )
    descriptor = json.loads((nokov / "asset_descriptions.json").read_text())
    hands = [
        side
        for side in ("left", "right")
        if any(key.startswith(side + "_hand") for key in descriptor["marker_sets"])
    ]
    if not hands:
        raise ValueError(f"No NOKOV hand marker set in {nokov}")
    if not (nokov / "nokov_markers.csv").is_file() or not list(nokov.glob("*skeleton*.csv")):
        raise ValueError(f"Missing NOKOV markers or skeleton in {nokov}")
    calibrations = list(ego.glob("*_calibration_camera.yaml"))
    if len(calibrations) != 1 or not (nokov / "nokov_rigid_bodies.csv").is_file():
        raise ValueError("Expected one camera calibration and a matching NOKOV rigid-body CSV")
    archives = list((ego / "part0001").glob("*.mcap"))
    if len(archives) > 1 or (ego / "part0002").exists():
        raise ValueError("Expected a single recording part")
    if not archives:
        raw_links(ego)
    out = (
        (args.output or REPO.parent / "work" / f"{name}_labels_{datetime.now():%Y%m%d_%H%M%S}")
        .expanduser()
        .resolve()
    )
    if any(out == p or out in p.parents or p in out.parents for p in (ego.resolve(), nokov.resolve(), REPO)):
        raise ValueError(f"Output overlaps input or source tree: {out}")
    placement = (profile_path.parent / cfg["marker_placement"]).resolve(strict=True)
    single_config = (profile_path.parent / cfg["single_hand_config"]).resolve(strict=True)
    from recordings.hands import pipeline
    single_policy = pipeline(profile)
    full_fit = len(hands) == 2 or single_policy == "unified_v4"
    mode = "adaptive_wrist_v4" if full_fit else "single_hand_temporal"
    obs = args.wilor_observations.expanduser().resolve(strict=True) if args.wilor_observations else None
    if obs is not None and not full_fit:
        raise ValueError("--wilor-observations applies to the two-hand v4 workflow")
    weights = cfg["observation_weights"]
    if set(weights) != {"checkpoint", "adapter", "detector", "model_config"}:
        raise ValueError("Expected detector, checkpoint, adapter and model_config")
    from label_export_settings import provenance, workspace_path
    weights = {k: workspace_path(REPO, v).resolve() for k, v in weights.items()}
    if mode == "adaptive_wrist_v4":
        (REPO / "models/mano/MANO_RIGHT.pkl").resolve(strict=True)
        if not obs and not physical:
            for path in weights.values():
                path.resolve(strict=True)
    if full_fit and media_option not in profile and (args.resume or args.publish):
        prior_settings = out / "settings.json"
        if prior_settings.is_file() and json.loads(prior_settings.read_text()).get(media_option, False):
            export_options[media_option] = True
    if export_options and not full_fit:
        raise ValueError("The requested export options require the signed v4 pipeline")
    window = {}
    if getattr(args, "sync_range", None) is not None:
        parts = args.sync_range.split(":")
        if len(parts) != 2 or not all(s.isascii() and s.isdecimal() for s in parts) or int(parts[0]) >= int(parts[1]):
            raise ValueError("--sync-range requires 0 <= START < END (exclusive)")
        if not full_fit or not physical:
            raise ValueError("Window export requires the signed SDK and optics fitting pipeline")
        window["sync_range"] = list(map(int, parts))
    if getattr(args, "preparation_source", None) is not None:
        if not window:
            raise ValueError("--preparation-source requires --sync-range")
        window["preparation_source"] = str(args.preparation_source.resolve(strict=True))
    settings = dict(
        **export_options,
        **window,
        mode=mode,
        hands=hands, present_hands=hands, single_hand_pipeline=single_policy,
        ego=str(ego.resolve()),
        nokov=str(nokov.resolve()),
        seed_alignment=str(seed),
        optimization_config=str(profile_path),
        optimization_config_content=profile,
        observation_source=str(obs) if obs else None,
        single_hand_config=json.loads(single_config.read_text()),
    )
    if not full_fit and (physical or policy["optical_holdout_camera"]):
        raise ValueError("Optical holdout requires the dual-hand pipeline")
    deterministic = profile.get("deterministic_contour", cfg.get("overrides", {}).get("parameters", {}).get("deterministic_contour", False))
    execution_profile = {"sync_mode": "imu_gyro", **profile} if "sync_mode" not in cfg.get("overrides", {}).get("parameters", {}) else profile
    actual = provenance(REPO,cfg,name,hands,weights,obs,seed,placement,single_config,deterministic,physical,execution_profile)
    actual["effective_parameters"].update(export_options)
    if stability.get("step4_robust_recovery") and not full_fit:
        raise ValueError("step4_robust_recovery requires the unified v4 fitting pipeline")
    if stability.get(wrist_stability.GEOMETRY_GUARD) and not full_fit:
        raise ValueError("wrist_reference_geometry_guard requires the unified v4 fitting pipeline")
    mcp_auto = actual["effective_parameters"][mcp_auto_select.OPTION]
    mcp_policy = mcp_auto_select.policy_mode(actual["effective_parameters"])
    sync_mode = actual["effective_parameters"]["sync_mode"]
    if not full_fit and sync_mode != "imu_gyro":
        raise ValueError("Multimodal sync currently requires the native dual-hand pipeline")
    settings["sync_mode"] = sync_mode
    settings["mcp_out_mode"] = actual["effective_parameters"]["mcp_out_mode"]
    actual["effective_parameters"].update(policy)
    actual["effective_parameters"].update(stability)
    settings.update(stability)
    from recordings import pose_settings
    prior = {key: actual["effective_parameters"][key] for key in ("pose_prior", "prior_weight")}
    if not full_fit and (prior["pose_prior"] != "wilor_pose2906" or "prior_weight" in profile):
        raise ValueError("Pose prior selection requires the dual-hand pipeline")
    settings.update(actual, **policy, **prior)
    enabled = actual["effective_parameters"]["deterministic_contour"]
    settings["deterministic_contour"] = enabled
    from determinism.solver_determinism import child_environment
    from determinism.fast_exact import resolve as resolve_fast, environment as fast_environment
    from determinism import gpu_queue
    requested_lock = os.environ.get(gpu_queue.LOCK_ENV)
    if (args.resume or args.publish) and (out/"settings.json").is_file():
        previous = json.loads((out/"settings.json").read_text())
        if previous.get("fast_exact", {}).get("recording_queue") and not requested_lock:
            requested_lock = previous["queue_gpu_lock"]
    fast = resolve_fast(profile, dual_hand=full_fit, batch=bool(requested_lock))
    from determinism import batched_fit
    batched = batched_fit.resolve(profile, dual_hand=full_fit)
    settings.update(batched)
    actual["effective_parameters"].update(batched)
    settings.update(fast)
    actual["effective_parameters"].update(fast)
    child_env = child_environment(os.environ) if enabled else os.environ.copy()
    child_env.update(pose_settings.environment(prior))
    child_env.update(gate.environment(policy, child_env))
    child_env.update(fast_environment(fast))
    child_env.update(batched_fit.environment(batched))
    gpu_lock = requested_lock if fast["fast_exact"]["recording_queue"] else None
    if gpu_lock:
        gpu_lock = str(Path(gpu_lock).expanduser().resolve())
        settings["queue_gpu_lock"] = gpu_lock
        child_env[gpu_queue.LOCK_ENV] = gpu_lock

    def compute(command, **kwargs):
        return gpu_queue.run(command, lock_path=gpu_lock, runner=subprocess.run, **kwargs)

    runtime = actual["runtime_parameters"]
    for key, diff in actual["signed_parameter_differences"].items():
        print(f"[config] {key}: {diff['signed']} -> {diff['effective']}",flush=True)
    fit_root = out / "fitting"
    legacy = fit_root / "legacy" / name
    from recordings import mcp_settings
    if args.resume or args.publish:
        saved = json.loads((out/"settings.json").read_text()) if (out/"settings.json").is_file() else {}
        if saved.get("effective_parameters", {}).get("mcp_out_decisions"):
            mcp_settings.record_decisions(settings, legacy)
        saved.pop("manual_review_warning", None)
        saved.pop("quality_alerts", None)
        saved.pop("mcp_auto_select", None)
        saved.pop("effective_sync_mode", None)
        if (
            not (out / "settings.json").is_file()
            or saved != settings
        ):
            raise ValueError("--resume requires matching recording, method, observations and settings")
    elif out.exists():
        raise FileExistsError(f"Use a new --output, or --resume for an existing run: {out}")
    print(f"[label-export] {', '.join(hands)} | {mode} | {out}", flush=True)
    if "requested_sync_mode" in settings:
        print(f"[sync] {name}: {settings['requested_sync_mode']} uses signed mode {sync_mode}", flush=True)
    result = out / "optimized"
    if mode == "adaptive_wrist_v4":
        print(
            ("[label-export] NOKOV SDK + working-camera RGB → steps 01–12 → v4 training labels" if physical else
             "[label-export] same-exposure WiLoR → signed steps 01–12 → v4 training labels and geometric validation"),
            flush=True,
        )
    else:
        print(
            "[label-export] single-hand NOKOV + SDK temporal fit; output uses the native temporal label format",
            flush=True,
        )
    if args.dry_run:
        return
    if args.publish:
        if mode != "adaptive_wrist_v4":
            raise ValueError("Publication requires the adaptive_wrist_v4 review")
        source = legacy
        if mcp_auto:
            selected = mcp_auto_select.read(result / "review/mcp_auto_select.json")
            source = Path(selected["selected_source"])
        compute(
            [sys.executable, "-Bu", str(PIPE / "v4/export.py"), "--settings", str(out/"settings.json"), str(source), str(result), "--publish"],
            check=True, env=child_env,
        )
        print("[published]", out / "published", flush=True)
        return
    out.mkdir(parents=True, exist_ok=args.resume)
    with (out / ".export.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(out / "settings.json", settings)
        pair = out / "raw_input"
        pair.mkdir(exist_ok=True)
        for dest, source in ((pair / ego.name, ego), (pair / "session_nokov" / "nokov", nokov)):
            dest.parent.mkdir(exist_ok=True)
            if not dest.exists():
                dest.symlink_to(source.resolve(), target_is_directory=True)
            if not dest.samefile(source):
                raise ValueError(f"Recording link changed: {dest}")
        if mode == "single_hand_temporal":
            if archives:
                converted = out / "converted"
                subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(PIPE / "stages/convert.py"),
                        "--group",
                        str(pair),
                        "--output",
                        str(converted),
                    ],
                    check=True, env=child_env,
                )
                pair = converted
            if cfg.get("overrides",{}).get("single_hand"):
                effective_single = dict(actual["single_hand_parameters"])
                effective_single["placement"] = str((single_config.parent/effective_single["placement"]).resolve(strict=True))
                single_config = out/"single_hand_effective.json"
                write_json(single_config,dict(schema_version=1,joint_refit=effective_single))
            inner = out / "native"
            cmd = [
                sys.executable,
                "-B",
                str(REPO / "label_export/export_ego_nokov_labels.py"),
                "--recording",
                str(pair),
                "--output",
                str(inner),
                "--seed-alignment",
                str(seed),
                "--optimization-config",
                str(single_config),
                "--workers",
                str(runtime["single_workers"]),
                "--source-fps",
                str(runtime["single_fps"]),
                "--sample-stride",
                str(runtime["single_baseline_stride"]),
            ]
            if (inner / "settings.json").is_file():
                cmd.append("--resume")
            compute(cmd, check=True, env=child_env)
            if not result.exists():
                result.symlink_to("native/optimized", target_is_directory=True)
            print("[training labels]", result / "dense/fit/final/export/merged", flush=True)
            return
        if gpu_lock and archives:
            # Step01 already verifies and reuses completed conversions under its
            # per-recording lock. Transfer this MCAP while another recording fits.
            subprocess.run(
                [sys.executable, "-B", str(PIPE / "stages/convert.py"),
                 "--group", str(pair), "--output", str(legacy / "converted")],
                check=True, env=child_env,
            )
        if not physical and obs is None:
            from recordings.inference import archive

            inference = out / "wilor"
            cmd = [
                "bash",
                str(REPO / "inference/run.sh"),
                "--input",
                str(ego / "part0001"),
                "--calibration",
                str(calibrations[0]),
                "--output",
                str(inference),
                "--batch-size",
                str(runtime["observation_batch_size"]),
                "--frame-batch-size",
                str(runtime["observation_frame_batch_size"]),
                "--preprocess-workers",
                str(runtime["observation_preprocess_workers"]),
            ]
            for k, v in weights.items():
                cmd.extend(["--" + k.replace("_", "-"), str(v)])
            compute(cmd, check=True, env={**(child_env or os.environ), "EGO_HAND_PYTHON": sys.executable})
            obs = out / "native_wilor.npz"
            if not obs.exists():
                archive(inference, obs)
        config = dict(
            **export_options,
            **window,
            mode="from_raw",
            fit_method="legacy",
            wrist_policy="adaptive_measured",
            id=name,
            raw_group=str(pair),
            present_hands=hands, single_hand_pipeline=single_policy,
            output_root=str(fit_root),
            initial_alignment=str(seed),
            camera_calibration=str(calibrations[0].resolve()),
            marker_placement=str(placement),
            mano_directory=str(REPO / "models/mano"),
            native_wilor=str(obs) if obs is not None else None,
            **policy,
            **stability,
            sync_mode=sync_mode,
            verify_exposure_clock=True,
        )
        if cfg.get("overrides",{}).get("parameters"):
            requested = cfg["overrides"]["parameters"]
            config["parameters"] = {
                key: requested[key] if key == "mcp_out_mm" else actual["effective_parameters"][key]
                for key in requested if key != "v4"
            }
        config.setdefault("parameters", {}).update(prior)
        if mcp_auto:
            config["parameters"]["mcp_out_mm"] = actual["effective_parameters"]["mcp_out_mm"]
            config["parameters"].pop(mcp_auto_select.OPTION, None)
        if actual["effective_parameters"]["mcp_out_mode"] != "fixed":
            config["mcp_out_mode"] = actual["effective_parameters"]["mcp_out_mode"]
        config["parameters"]["sync_mode"] = sync_mode
        config["deterministic_contour"] = enabled
        if fast["fast_exact_pipeline"]:
            config.update(fast)
        if batched["batched_window_fit"]:
            config.update(batched)
        resolved = out / "recording.yaml"
        resolved.write_text(yaml.safe_dump(config, sort_keys=False))
        if single_policy == "unified_v4":
            write_json(out / "recording.json", config)
        cmd = [sys.executable, "-Bu", str(PIPE / "export_glove_labels.py"), "--config", str(resolved)]
        if fit_root.exists():
            cmd.append("--resume")
        with report_activity("拟合流程启动中", lambda: fitting_status(legacy)) as console:
            fit_env = {**child_env, "EGO_CALIBRATION_PROGRESS": str(legacy / "records/step03/calibration_progress.json")}
            compute(cmd, check=True, env=fit_env, **console)
        if sync_mode == "auto_fallback":
            from stages.synchronize import SYNC_SELECTION
            sync = legacy / "native/processed/alignment/synchronization" / SYNC_SELECTION
            settings["effective_sync_mode"] = json.loads(sync.read_text())["effective_sync_mode"]
            write_json(out / "settings.json", settings)
        elif "requested_sync_mode" in settings:
            settings["effective_sync_mode"] = sync_mode
            write_json(out / "settings.json", settings)
        if mcp_settings.mode(config) != "fixed":
            mcp_settings.record_decisions(settings, legacy)
            write_json(out / "settings.json", settings)
        ranking = out / "mcp_auto_select"
        base_result = ranking / "default/optimized" if mcp_auto else result
        if mcp_auto:
            base_result.parent.mkdir(parents=True, exist_ok=True)
        with report_activity("12 步拟合已完成，正在导出并验证 v4 标签", lambda: postfit_status(out)) as console:
            compute(
                [sys.executable, "-Bu", str(PIPE / "v4/export.py"), "--settings", str(out/"settings.json"),
                 str(legacy), str(base_result)], check=True, env=child_env, **console
            )
        auto_proof = None
        if mcp_auto:
            from recordings.mcp_auto_evidence import Candidate
            from recordings.mcp_auto_replay import replay

            def alternative(amounts):
                suffix = "_".join(f"{hand}-{mm:g}" for hand, mm in amounts.items())
                return replay(legacy, ranking / suffix, settings, amounts, compute, child_env)

            with report_activity("MCP 自动选档与质量复核", lambda: postfit_status(out)):
                final, auto_proof = mcp_auto_select.coordinate(
                    name, hands, Candidate(legacy, base_result), ranking, alternative, mode=mcp_policy)
                mcp_auto_select.install(final, auto_proof, out)
            settings["mcp_auto_select"] = {
                key: auto_proof[key] for key in ("final_mm", "replay_count", "manual_review_reasons")
            }
            print(f"[mcp-auto-select] {auto_proof['final_mm']} | {result / 'review/mcp_auto_select.json'}", flush=True)
        alert_path = result / "review/quality_alerts.json"
        if alert_path.is_file():
            alerts = json.loads(alert_path.read_text())
            warning = auto_proof["manual_review_warning"] if auto_proof else alerts["manual_review_warning"]
            settings["manual_review_warning"] = warning
            settings["quality_alerts"] = {
                key: alerts[key] for key in ("alerts", "unavailable_metrics")
            }
            write_json(out / "settings.json", settings)
            reasons = ", ".join(f"{item['hand']}/{item['metric']}" for item in alerts["alerts"])
            print(f"[quality] manual_review_warning={str(warning).lower()}"
                  f"{' ' + reasons if reasons else ''} | {alert_path}", flush=True)
        print("[training labels]", result, flush=True)
        if settings.get(media_option):
            print("[review media on demand]", REPO / "label_export/render_review_media.py", out, flush=True)
        else:
            print("[final video]", result / "review/camera0_full.mp4", flush=True)
