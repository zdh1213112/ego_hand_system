#!/usr/bin/env python3
"""Schedule paired recording exports. All fitting commands use the regular public exporter."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

MODULE = Path(__file__).resolve().parent
sys.path.insert(0, str(MODULE/'pipeline'))
from determinism.fast_exact import resolve
from determinism.gpu_queue import LOCK_ENV, default_lock, run as run_with_lease


def inputs(manifest, config, resume):
    jobs = json.loads(manifest.read_text())
    if not isinstance(jobs, list) or not jobs:
        raise ValueError('The manifest must be a nonempty JSON list')
    commands, outputs, sources = [], [], []
    for job in jobs:
        if not isinstance(job, dict) or set(job) - {'recording','ego','nokov','output','wilor_observations'}:
            raise ValueError('Unknown recording manifest fields')
        keys = {k for k in ('recording','ego','nokov') if k in job}
        if keys not in ({'recording'}, {'ego','nokov'}) or 'output' not in job:
            raise ValueError('Each recording needs output and either recording or both ego and nokov')
        paths = {k: (manifest.parent/Path(v).expanduser()).resolve() for k,v in job.items()}
        output = paths['output']
        cmd = [sys.executable,'-B',str(MODULE/'export_ego_nokov_labels.py'),'--optimization-config',str(config)]
        for key, path in paths.items():
            if key != 'output':
                if not path.exists():
                    raise FileNotFoundError(path)
                sources.append(path)
            cmd += ['--'+key.replace('_','-'),str(path)]
        if output.exists():
            if not resume or not (output/'settings.json').is_file():
                raise FileExistsError(output)
            cmd.append('--resume')
        if any(prior == output or prior in output.parents or output in prior.parents for prior in outputs):
            raise ValueError('Queued recording output roots overlap')
        outputs.append(output)
        commands.append((output,cmd))
    for output in outputs:
        if any(output==src or output in src.parents or src in output.parents for src in sources):
            raise ValueError('A queued output overlaps a recording input')
    return commands


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=
        'JSON example: [{"recording":"raw/183304","output":"out/183304"}]. '
        'Relative job paths are resolved beside the manifest.')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--optimization-config', type=Path, required=True)
    parser.add_argument('--gpu-lock', type=Path, help='Shared lock file for this GPU, common to all cooperating batches')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = args.optimization_config.resolve(strict=True)
    jobs = inputs(args.manifest.resolve(strict=True), config, args.resume)
    queued = resolve(json.loads(config.read_text()),batch=True)['fast_exact']['recording_queue']
    lock = (args.gpu_lock or default_lock()).resolve()
    env = {**os.environ, LOCK_ENV:str(lock)}

    def export(job):
        output, cmd = job
        output.parent.mkdir(parents=True, exist_ok=True)
        logfile = output.with_name(output.name+'.queue.log')
        with logfile.open('a') as stream:
            previous = output/'settings.json'
            resume_serial = previous.is_file() and not json.loads(previous.read_text()).get('fast_exact',{}).get('recording_queue')
            if not queued or resume_serial:
                # Serial children keep their original settings while sharing the same GPU lease.
                original_env = {k:v for k,v in env.items() if k!=LOCK_ENV}
                result = run_with_lease(cmd, lock_path=lock, env=original_env, stdout=stream,stderr=subprocess.STDOUT)
            else:
                result = subprocess.run(cmd,env=env,stdout=stream,stderr=subprocess.STDOUT)
        print(f'{output}: exit {result.returncode}, log {logfile}',flush=True)
        return result.returncode

    with ThreadPoolExecutor(max_workers=2 if queued else 1) as pool:
        statuses = list(pool.map(export, jobs))
    return int(any(statuses))


if __name__ == '__main__':
    sys.exit(main())
