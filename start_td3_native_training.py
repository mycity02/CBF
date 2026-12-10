"""Launch a fresh, isolated native TD3 run without overwriting earlier runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


def write_json(path, payload):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--steps', type=int, default=1_000_000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--data_dir', default='Baseline Scenarios/scenarionet_waymo_training_500')
    parser.add_argument('--eval_data_dir', default=None)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.name) or args.steps <= 0:
        parser.error('Use a simple unique run name and a positive timestep budget')
    root = Path(__file__).resolve().parent
    data = (root / args.data_dir).resolve()
    scenes = sorted(data.glob('sd_*.pkl'))
    if not scenes:
        parser.error(f'No native scenario files found in {data}')
    validation = (root / args.eval_data_dir).resolve() if args.eval_data_dir else None
    if validation is not None and (validation == data or not list(validation.glob('sd_*.pkl'))):
        parser.error('Provide a separate nonempty native validation directory, or omit evaluation')
    run = root / 'training_runs' / args.name
    run.parent.mkdir(exist_ok=True)
    run.mkdir(exist_ok=False)  # Refuse name reuse, even if an earlier launch failed.
    snapshot = run / 'source_snapshot'
    snapshot.mkdir()
    sources = [Path(__file__), root/'bmt/rl_train/train/train_td3.py',
               root/'bmt/rl_train/train/customized_td3.py']
    hashes = {}
    for source in sources:
        hashes[str(source.relative_to(root))] = hashlib.sha256(source.read_bytes()).hexdigest()
        shutil.copy2(source, snapshot/source.name)
    scenario_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in scenes}
    arguments = [sys.executable, '-u', '-m', 'bmt.rl_train.train.train_td3',
                 '--data_dir', str(data), '--save_path', str(run), '--exp_name', args.name,
                 '--training_step', str(args.steps), '--seed', str(args.seed), '--lr', '0.0001',
                 '--horizon', '100', '--eval_horizon', '100',
                 '--eval_freq', '50000' if validation else '0',
                 '--num_eval_envs', '1' if validation else '0',
                 '--eval_ep', '100' if validation else '0']
    if validation:
        arguments.extend(['--eval_data_dir', str(validation)])
    environment = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1',
                       PYTHONIOENCODING='utf-8')
    # Keep optional library temporary artifacts scoped to this new run.
    temporary = run / 'tmp'
    temporary.mkdir()
    environment.update(TMP=str(temporary), TEMP=str(temporary))
    metadata = dict(run_name=args.name, target_timesteps=args.steps, seed=args.seed,
                    from_scratch=True, rta_enabled=False, closed_loop=False,
                    native_data_directory=str(data), native_scenario_count=len(scenes),
                    validation_directory=str(validation) if validation else None,
                    validation_note=('independent validation configured' if validation else
                        'No separate native validation dataset available; periodic evaluation disabled. '
                        'Training return is not independent validation or evidence of convergence.'),
                    checkpoint_frequency=50000, command=arguments,
                    source_sha256=hashes, scenario_sha256=scenario_hashes,
                    created_at_unix=time.time(), git_commit=subprocess.check_output(
                        ['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
                    git_worktree_status=subprocess.check_output(
                        ['git', 'status', '--short'], cwd=root, text=True).splitlines())
    write_json(run/'run_manifest.json', metadata)
    options = {}
    if os.name == 'nt':
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = subprocess.SW_HIDE
        options.update(startupinfo=startup, creationflags=(
            subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP))
    else:
        options['start_new_session'] = True
    with (run/'train_stdout.log').open('xb') as stdout, (run/'train_stderr.log').open('xb') as stderr:
        process = subprocess.Popen(arguments, cwd=root, env=environment,
                                   stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, **options)
    launch = dict(pid=process.pid, launched_at_unix=time.time(), output_directory=str(run),
                  command=arguments, status='process_started_not_yet_verified')
    write_json(run/'launch.json', launch)
    print(json.dumps(launch, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
