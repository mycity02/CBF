"""Change only vehicle-collision termination; keep both collision definitions."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT/'training_runs/td3_waymo_native_1m_20261116_seed0_fg/seed_0_final.zip'
COHORTS = {
    'native100': ('Baseline Scenarios/scenarionet_waymo_training_500', 100),
    'rear100': ('Adv-BMT scenarios/rear_attack_eval_100', 100),
    'rear18': ('Adv-BMT scenarios/rear_collision_confirmed_v2_18', 18),
}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pack(report):
    s, es = report['summary'], report['episodes']
    n = len(es)
    return dict(episodes=n, reward=s['reward'], completion=s['completion'],
        any_episode_collision_rate=sum(bool(e['collision']) for e in es)/n,
        final_frame_collision_rate=sum(bool(e['crash']) for e in es)/n,
        any_vehicle_collision_rate=sum(e['protocol_audit']['any_vehicle_collision'] for e in es)/n,
        final_vehicle_collision_rate=sum(e['protocol_audit']['final_vehicle_collision'] for e in es)/n,
        road_event_rate=sum(bool(e['out_of_road']) for e in es)/n,
        arrival_rate=sum(bool(e['arrive_dest']) for e in es)/n,
        clean_arrival_rate=sum(bool(e['arrive_dest'] and not e['collision']
                                   and not e['out_of_road']) for e in es)/n,
        collision_then_arrival_count=sum(bool(e['collision'] and e['arrive_dest']) for e in es),
        earlier_collision_but_final_frame_clear_count=sum(bool(e['collision'] and not e['crash']) for e in es),
        average_episode_steps=s['avg_length'], avg_speed_mps=s['avg_speed_mps'],
        degenerate_scenarios=s['degenerate_scenario_count'],
        termination_counts=s['termination_counts'])


def close_values(a, b):
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-5)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(close_values(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(close_values(a[k], b[k]) for k in a)
    return a == b


def compare_pairs(strict, continuing):
    a, b = strict['reproducibility'], continuing['reproducibility']
    assert a['checkpoint_sha256'] == b['checkpoint_sha256']
    assert a['scenario_sha256'] == b['scenario_sha256']
    assert a['scenario_hashes_unchanged'] and b['scenario_hashes_unchanged']
    ca, cb = dict(strict['environment_config']), dict(continuing['environment_config'])
    assert ca.pop('crash_vehicle_done') is True and cb.pop('crash_vehicle_done') is False
    assert ca == cb, 'An environment setting other than vehicle collision termination changed'
    assert [e['scenario_index'] for e in strict['episodes']] == [e['scenario_index'] for e in continuing['episodes']]
    initial_mismatches, prefix_mismatches, collision_recovery = [], [], []
    for x, y in zip(strict['episodes'], continuing['episodes']):
        ax, ay = x['protocol_audit'], y['protocol_audit']
        index = x['scenario_index']
        if not close_values(ax['initial_state'], ay['initial_state']):
            initial_mismatches.append(index)
        sx, sy = ax['step_trace'], ay['step_trace']
        if len(sy) < len(sx) or not close_values(sx, sy[:len(sx)]):
            prefix_mismatches.append(index)
        if x['collision'] and y['arrive_dest']:
            collision_recovery.append(index)
    return dict(same_checkpoint_scenarios_and_other_config=True,
                initial_state_mismatch_indices=initial_mismatches,
                shared_trajectory_prefix_mismatch_indices=prefix_mismatches,
                strict_collision_then_continuing_arrival_indices=collision_recovery)


def worker(cohort, terminate, output):
    import numpy as np
    from eval_td3_policy import build_eval_env, load_td3_model
    from eval_td3_policy_rta import evaluate
    from eval_rear_attack_timing import RearAttackAuditEnv

    def snapshot(env):
        def vehicle(v):
            return dict(position=np.asarray(v.position)[:2].tolist(),
                        velocity=np.asarray(v.velocity)[:2].tolist(), heading=float(v.heading_theta),
                        length=float(v.LENGTH), width=float(v.WIDTH))
        traffic = [vehicle(v) for v in env.engine.traffic_manager.vehicles if v is not env.agent]
        traffic.sort(key=lambda v: (v['position'], v['velocity'], v['length'], v['width']))
        return dict(ego=vehicle(env.agent), traffic=traffic)

    class Audit(RearAttackAuditEnv):
        def __init__(self, env):
            super().__init__(env)
            self.protocol_audits = []

        def reset(self, *args, **kwargs):
            result = super().reset(*args, **kwargs)
            self.current_protocol = dict(initial_state=snapshot(self.env), step_trace=[],
                any_vehicle_collision=False, final_vehicle_collision=False)
            return result

        def step(self, action):
            requested = np.asarray(action).copy().tolist()
            result = super().step(action)
            info = result[4]
            record = self.current_protocol
            vehicle_collision = bool(info.get('crash_vehicle', False))
            record['any_vehicle_collision'] |= vehicle_collision
            record['final_vehicle_collision'] = vehicle_collision
            record['step_trace'].append(dict(action=requested,
                ego_position=np.asarray(self.env.agent.position)[:2].tolist(),
                ego_velocity=np.asarray(self.env.agent.velocity)[:2].tolist(),
                ego_heading=float(self.env.agent.heading_theta),
                crash=bool(info.get('crash', False)), crash_vehicle=vehicle_collision,
                out_of_road=bool(info.get('out_of_road', False)),
                route_completion=float(info.get('route_completion', 0.))))
            if result[2] or result[3]:
                self.protocol_audits.append(record)
            return result

    relative_data, count = COHORTS[cohort]
    data = ROOT/relative_data
    hashes = {p.name: digest(p) for p in sorted(data.glob('sd_*.pkl'))}
    model_hash = digest(MODEL)
    model = load_td3_model(MODEL, 'cpu')
    env, available = build_eval_env(data, 100, 0, crash_vehicle_done=terminate)
    config = env.config.get_dict()
    # JSON roundtrip normalizes tuples and stores class identities explicitly.
    config = json.loads(json.dumps(config, default=lambda x: repr(x), sort_keys=True))
    wrapped = Audit(env)
    try:
        summary, episodes = evaluate(model, wrapped, count, 0, available, True, None)
        assert len(wrapped.protocol_audits) == count
        for e, audit, rear_audit in zip(episodes, wrapped.protocol_audits, wrapped.audits):
            e['protocol_audit'], e['rear_attack_audit'] = audit, rear_audit
        assert [e['scenario_index'] for e in episodes] == list(range(count))
        assert not summary['rta_enabled']
        assert all(bool(e['collision']) == any(s['crash'] for s in e['protocol_audit']['step_trace']) for e in episodes)
        report = dict(checkpoint=str(MODEL), eval_data_dir=str(data), rta_enabled=False,
            crash_vehicle_done=terminate, environment_config=config, summary=summary, episodes=episodes,
            reproducibility=dict(checkpoint_sha256=model_hash, scenario_sha256=hashes,
                scenario_hashes_unchanged=all(digest(data/name) == h for name, h in hashes.items()),
                source_sha256={str(p.relative_to(ROOT)): digest(p) for p in [
                    Path(__file__), ROOT/'eval_td3_policy.py', ROOT/'eval_td3_policy_rta.py',
                    ROOT/'eval_rear_attack_timing.py', ROOT/'bmt/rl_train/train/customized_td3.py']}))
        report['protocol_metrics'] = pack(report)
        save(output, report)
        print(json.dumps(report['protocol_metrics'], ensure_ascii=False), flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--worker', choices=list(COHORTS))
    parser.add_argument('--termination', choices=['true', 'false'])
    args = parser.parse_args()
    output = (ROOT/args.out_dir).resolve()
    if args.worker:
        sys.path.insert(0, str(ROOT))
        return worker(args.worker, args.termination == 'true', output)
    output.mkdir(parents=True, exist_ok=False)
    save(output/'manifest.json', dict(created_unix=time.time(), model=str(MODEL),
        checkpoint_sha256=digest(MODEL), rta_enabled=False, device='cpu', deterministic=True,
        horizon=100, start_index=0, cohorts=COHORTS,
        changed_setting='crash_vehicle_done only',
        caveat='Not a paper replication: native100 is in-sample; rear cohorts are development data.'))

    def run(cohort, setting):
        stem = f'{cohort}_terminate_{setting}'
        temporary = output/f'tmp_{stem}'
        temporary.mkdir()
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8', TMP=str(temporary), TEMP=str(temporary))
        with (output/f'{stem}.log').open('xb') as log:
            result = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()),
                '--worker', cohort, '--termination', setting, '--out_dir', str(output/f'{stem}.json')],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        if result.returncode:
            raise RuntimeError(f'{stem} failed; see {output/stem}.log')
        report = read(output/f'{stem}.json')
        print(json.dumps(dict(cohort=cohort, crash_vehicle_done=setting,
                              **report['protocol_metrics']), ensure_ascii=False), flush=True)
        return cohort, setting, report

    reports = {}
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(run, cohort, setting) for cohort in COHORTS for setting in ['true', 'false']]
        for future in as_completed(futures):
            cohort, setting, report = future.result()
            reports.setdefault(cohort, {})[setting] = report
    results = {}
    for cohort, arms in reports.items():
        check = compare_pairs(arms['true'], arms['false'])
        prior = read(ROOT/f'analysis_outputs/td3_1m_eval_20261116/new_1m_{cohort}.json')['summary']
        reproduced = {key: math.isclose(arms['true']['summary'][key], prior[key], abs_tol=1e-9)
                      for key in ['reward', 'completion', 'collision', 'out_of_road_rate',
                                  'arrive_dest_rate', 'avg_speed_mps']}
        results[cohort] = dict(terminate_true=arms['true']['protocol_metrics'],
            terminate_false=arms['false']['protocol_metrics'], paired_checks=check,
            prior_strict_results_reproduced=reproduced)
    save(output/'summary.json', dict(status='complete', rta_enabled=False, results=results,
        caveat='Changing termination or collision definitions does not improve the frozen policy. '
               'Different scenarios, seed count and evaluation data still prevent a paper replication claim.'))
    print(f'Complete: {output/"summary.json"}', flush=True)


if __name__ == '__main__':
    main()
