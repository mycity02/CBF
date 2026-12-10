"""Fixed-cohort, RTA-off evaluation of the old and newly trained native TD3."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(report):
    s, es = report['summary'], report['episodes']
    return dict(episodes=len(es), reward=s['reward'], completion=s['completion'],
                collisions=sum(bool(e['collision']) for e in es),
                road_events=sum(bool(e['out_of_road']) for e in es),
                arrivals=sum(bool(e['arrive_dest']) for e in es),
                clean_arrivals=sum(bool(e['arrive_dest'] and not e['collision']
                                        and not e['out_of_road']) for e in es),
                termination_counts=s['termination_counts'], avg_speed_mps=s['avg_speed_mps'],
                degenerate_scenarios=s['degenerate_scenario_count'],
                confirmed_rear_collisions=s['rear_attack_coverage']['rear_collision_episodes'],
                valid_dynamic={k: v for k, v in s.items() if k.startswith('valid_dynamic_')})


def training_curve(root, output):
    import numpy as np
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    run = root/'training_runs/td3_waymo_native_1m_20261116_seed0_fg'
    events = EventAccumulator(str(run/'tensorboard/TD3_1'), size_guidance={'scalars': 0})
    events.Reload()
    entries = events.Scalars('rollout/ep_rew_mean')
    blocks = []
    for low in range(0, 1_000_000, 50_000):
        values = [e.value for e in entries if low <= e.step < low+50_000]
        if values:
            blocks.append(dict(from_step=low, to_step=low+50_000, logged_points=len(values),
                               mean=float(np.mean(values)), std=float(np.std(values)),
                               minimum=min(values), maximum=max(values)))
    result = dict(note='Training rolling episode return, not independent validation. '
                       'Block values are averages of overlapping logged training means.',
                  status=read(run/'training_status.json'), blocks=blocks,
                  last_logged_points=[dict(step=e.step, reward=e.value) for e in entries[-5:]])
    save(output/'training_curve_summary.json', result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot([e.step for e in entries], [e.value for e in entries], color='#2878b5',
            linewidth=.7, alpha=.65, label='Logged rolling episode return')
    ax.plot([(b['from_step']+b['to_step'])/2 for b in blocks], [b['mean'] for b in blocks],
            color='#e07b20', linewidth=2, label='50k-step block mean')
    for step in [300_000, 500_000, 750_000, 1_000_000]:
        ax.axvline(step, color='grey', linewidth=.6, alpha=.4)
    ax.set(xlabel='Environment steps', ylabel='Training return',
           title='New native TD3: training return (not held-out validation)')
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output/'training_return.png', dpi=160)
    plt.close(fig)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = (root/args.out_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    run = root/'training_runs/td3_waymo_native_1m_20261116_seed0_fg'
    models = {'old_300k': root/'td3_waymo_native/seed_0_300000_steps.zip',
              'new_300k': run/'seed_0_300000_steps.zip',
              'new_500k': run/'seed_0_500000_steps.zip',
              'new_750k': run/'seed_0_750000_steps.zip',
              'new_1m': run/'seed_0_final.zip'}
    cohorts = {
        'native100': ('Baseline Scenarios/scenarionet_waymo_training_500', 100,
                      'In-training-set diagnostic; NOT held-out validation.'),
        'rear100': ('Adv-BMT scenarios/rear_attack_eval_100', 100,
                    'Previously used development cohort; NOT untouched test data.'),
        'rear18': ('Adv-BMT scenarios/rear_collision_confirmed_v2_18', 18,
                   'Rear-collision-selected development challenge; NOT population prevalence.')}
    sources = ['eval_rear_attack_timing.py', 'eval_td3_policy.py', 'eval_td3_policy_rta.py',
               'bmt/rl_train/train/customized_td3.py']
    manifest = dict(created_unix=time.time(), rta_enabled=False, deterministic=True,
                    device='cpu', horizon=100, start_index=0, workers=args.workers,
                    models={key: dict(path=str(path), sha256=sha256(path)) for key, path in models.items()},
                    cohorts={key: dict(path=value[0], episodes=value[1], caveat=value[2])
                             for key, value in cohorts.items()},
                    source_sha256={name: sha256(root/name) for name in sources})
    save(output/'manifest.json', manifest)
    curve = training_curve(root, output)

    def evaluate_job(model_name, cohort_name):
        data, count, _ = cohorts[cohort_name]
        stem = f'{model_name}_{cohort_name}'
        destination = output/f'{stem}.json'
        temporary = output/f'tmp_{stem}'
        temporary.mkdir()
        environment = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                           OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1',
                           PYTHONIOENCODING='utf-8', TMP=str(temporary), TEMP=str(temporary))
        command = [sys.executable, '-u', str(root/'eval_rear_attack_timing.py'),
                   '--eval_data_dir', str(root/data), '--ckpt_path', str(models[model_name]),
                   '--num_episodes', str(count), '--horizon', '100', '--start_index', '0',
                   '--device', 'cpu', '--rta_plugin', 'none', '--out', str(destination)]
        started = time.time()
        with (output/f'{stem}.log').open('xb') as log:
            result = subprocess.run(command, cwd=root, env=environment, stdout=log,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=1800)
        if result.returncode:
            raise RuntimeError(f'{stem} failed; see {output/stem}.log')
        report = read(destination)
        provenance = report['reproducibility']
        assert provenance['checkpoint_sha256'] == manifest['models'][model_name]['sha256']
        assert provenance['scenario_hashes_unchanged']
        assert [e['scenario_index'] for e in report['episodes']] == list(range(count))
        assert not report['summary']['rta_enabled']
        assert abs(report['summary']['control_step_seconds']-.1) < 1e-8
        packed = metrics(report)
        assert sum(packed['termination_counts'].values()) == count
        print(json.dumps(dict(model=model_name, cohort=cohort_name, elapsed_s=round(time.time()-started, 1),
                              **packed), ensure_ascii=False), flush=True)
        return model_name, cohort_name, report, packed

    rows, references, failures = {}, {}, []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(evaluate_job, model_name, cohort_name)
                   for model_name in models for cohort_name in cohorts]
        for future in as_completed(futures):
            try:
                model_name, cohort_name, report, packed = future.result()
                signature = (report['reproducibility']['scenario_sha256'], packed['degenerate_scenarios'])
                if cohort_name in references:
                    assert signature == references[cohort_name], 'Cohort changed between checkpoints'
                references[cohort_name] = signature
                rows.setdefault(model_name, {})[cohort_name] = packed
            except Exception as error:
                failures.append(str(error))
                print(f'FAILED: {error}', flush=True)
    assert all(sha256(root/name) == value for name, value in manifest['source_sha256'].items())
    save(output/'summary.json', dict(status='complete' if not failures else 'incomplete',
         caveat='Single seed; native cohort is in-sample; adversarial cohorts have been used for development. '
                'No unseen-set convergence or generalization claim.', rta_enabled=False,
         results=rows, failures=failures, training_curve=curve,
         paired_cohort_and_checkpoint_hash_checks_passed=not failures))
    if failures:
        raise SystemExit(1)
    print(f'Complete: {output / "summary.json"}', flush=True)


if __name__ == '__main__':
    main()
