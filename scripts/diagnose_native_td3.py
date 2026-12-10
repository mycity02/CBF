"""Isolated native-policy diagnosis; never changes training or RTA defaults."""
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
DATA = ROOT / 'Baseline Scenarios/scenarionet_waymo_training_500'
MODEL = ROOT / 'training_runs/td3_waymo_native_1m_20261116_seed0_fg/seed_0_final.zip'
PROTOCOLS = {
    'current': (True, False),
    'paper_code': (False, False),
    'training_rules': (False, True),
    'relaxed_road_collision_stop': (True, True),
}


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(episodes):
    if not episodes:
        return {}
    n = len(episodes)
    mean = lambda key: sum(e[key] for e in episodes) / n
    return dict(count=n, reward=mean('reward'), completion=mean('completion'),
                raw_completion=mean('raw_completion'), collision_rate=mean('collision'),
                final_collision_rate=mean('final_collision'), road_rate=mean('out_of_road'),
                arrival_rate=mean('arrive_dest'), clean_arrival_rate=mean('clean_arrival'),
                steps=mean('steps'), short_route_count=sum(e['route_length'] < 2 for e in episodes))


def worker(protocol, count, output):
    print(f'Initializing diagnostic worker: {protocol}, count={count}', flush=True)
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import torch
    from eval_td3_policy import build_eval_env, load_td3_model

    torch.set_num_threads(1)
    terminate, relaxed = PROTOCOLS[protocol]
    env, available = build_eval_env(DATA, 100, 0, crash_vehicle_done=terminate)
    # Only this diagnostic environment is changed, before its engine is initialized.
    env.config['relax_out_of_road_done'] = relaxed
    config = json.loads(json.dumps(env.config.get_dict(), default=repr))
    model = load_td3_model(MODEL, 'cpu')
    episodes = []
    started = time.time()

    def report():
        return dict(protocol=protocol, model=str(MODEL), model_sha256=digest(MODEL),
                    rta_enabled=False, environment_config=config,
                    elapsed_seconds=time.time() - started,
                    summary=summarize(episodes), first100=summarize(episodes[:100]),
                    moving_routes=summarize([e for e in episodes if e['route_length'] >= 2]),
                    first100_moving_routes=summarize([e for e in episodes[:100] if e['route_length'] >= 2]),
                    short_routes=summarize([e for e in episodes if e['route_length'] < 2]),
                    episodes=episodes)

    try:
        for index in range(min(count, available)):
            observation, _ = env.reset(seed=index)
            route_length = float(env.agent.navigation.reference_trajectory.length)
            scenario_file = env.engine.data_manager.current_scenario_file_name
            data = env.engine.data_manager.current_scenario
            initial = dict(position=np.asarray(env.agent.position).tolist(),
                           velocity=np.asarray(env.agent.velocity).tolist(),
                           heading=float(env.agent.heading_theta),
                           route_completion=float(env.agent.navigation.route_completion))
            collision = False
            first_collision = None
            trace = []
            for step in range(1, 102):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(action)
                hit = bool(info.get('crash', False))
                if hit and not collision:
                    first_collision = step
                collision |= hit
                v = env.agent
                trace.append(dict(step=step, reward=float(reward), action=np.asarray(action).tolist(),
                                  position=np.asarray(v.position).tolist(),
                                  speed=float(v.speed), lateral=float(v.navigation.current_lateral),
                                  completion=float(info['route_completion']), crash=hit,
                                  sidewalk=bool(v.crash_sidewalk),
                                  yellow_line=bool(v.on_yellow_continuous_line),
                                  white_line=bool(v.on_white_continuous_line)))
                if terminated or truncated:
                    break
            else:
                raise AssertionError('Horizon termination missing')
            arrive, road = bool(info['arrive_dest']), bool(info['out_of_road'])
            raw = float(info['route_completion'])
            episodes.append(dict(index=index, scenario_file=scenario_file,
                                 scenario_id=data['id'], initial=initial, route_length=route_length,
                                 reward=float(info['episode_reward']), steps=step,
                                 raw_completion=raw, completion=max(0., min(1., raw)),
                                 collision=collision, final_collision=bool(info['crash']),
                                 first_collision_step=first_collision, out_of_road=road,
                                 arrive_dest=arrive, clean_arrival=arrive and not road and not collision,
                                 terminated=bool(terminated), truncated=bool(truncated), trace=trace))
            if (index + 1) % 10 == 0:
                save(output, report())
                print(json.dumps(dict(protocol=protocol, **summarize(episodes))), flush=True)
        final = report()
        save(output, final)
        return final
    finally:
        env.close()


def dataset_audit(output):
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from metadrive.scenario.utils import read_dataset_summary, read_scenario_data
    from metadrive.scenario.parse_object_state import parse_full_trajectory, get_idm_route

    _, lookup, mapping = read_dataset_summary(DATA)
    records = []
    for index, filename in enumerate(lookup):
        path = DATA / mapping[filename] / filename
        data = read_scenario_data(path, centralize=True)
        track = data.get_sdc_track()
        state = track['state']
        valid = np.asarray(state['valid'], dtype=bool)
        xy = np.asarray(state['position'])[:, :2]
        trajectory = parse_full_trajectory(track)
        lane = get_idm_route(trajectory)
        delta = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        records.append(dict(index=index, filename=filename, sha256=digest(path), id=data['id'],
                            raw_valid_distance=float(delta[valid[1:] & valid[:-1]].sum()),
                            displacement=float(np.linalg.norm(xy[-1] - xy[0])),
                            frame_count=len(xy), valid_frames=int(valid.sum()),
                            parsed_frame_count=len(trajectory), route_length=float(lane.length),
                            max_position_jump=float(delta.max()),
                            max_speed=float(np.linalg.norm(state['velocity'], axis=1)[valid].max())))

    def group(xs):
        return dict(count=len(xs), short_routes=sum(e['route_length'] < 2 for e in xs),
                    raw_distance_under2=sum(e['raw_valid_distance'] < 2 for e in xs),
                    invalid_ego_tracks=sum(e['valid_frames'] < e['frame_count'] for e in xs),
                    truncated_by_parser=sum(e['parsed_frame_count'] < e['frame_count'] for e in xs),
                    mean_route_length=sum(e['route_length'] for e in xs) / len(xs))

    result = dict(first100=group(records[:100]), remaining400=group(records[100:]),
                  all500=group(records), records=records)
    save(output, result)
    print(json.dumps({k: result[k] for k in ['first100', 'remaining400', 'all500']}), flush=True)


def finalize(output):
    """Validate the bounded 100-scene experiment and preserve its limitations."""
    paths = dict(current='current.json', paper_code='paper_code.json',
                 training_rules='training_rules_100.json',
                 relaxed_road_collision_stop='relaxed_road_collision_stop_100.json')
    paths = {name: path if (output / path).exists() else name + '.json'
             for name, path in paths.items()}
    reports = {name: json.loads((output / path).read_text(encoding='utf-8'))
               for name, path in paths.items()}
    data = json.loads((output / 'dataset.json').read_text(encoding='utf-8'))
    model_hash = digest(MODEL)
    reference_config = reports['current']['environment_config']
    checks = {}
    for name, report in reports.items():
        assert report['model_sha256'] == model_hash
        assert report['rta_enabled'] is False
        assert len(report['episodes']) == 100
        assert [e['index'] for e in report['episodes']] == list(range(100))
        assert all(e['scenario_file'] == data['records'][e['index']]['filename']
                   for e in report['episodes'])
        assert all(math.isclose(e['route_length'], data['records'][e['index']]['route_length'],
                                rel_tol=1e-6, abs_tol=1e-8) for e in report['episodes'])
        config = report['environment_config']
        different = {k for k in reference_config if config[k] != reference_config[k]}
        assert different <= {'crash_vehicle_done', 'relax_out_of_road_done'}
        assert (config['crash_vehicle_done'], config['relax_out_of_road_done']) == PROTOCOLS[name]
        checks[name] = dict(episodes=100, checkpoint_and_scenarios_verified=True,
                            changed_environment_keys=sorted(different))
    assert all(digest(DATA / e['filename']) == e['sha256'] for e in data['records'])

    old_dir = ROOT / 'analysis_outputs/td3_collision_protocol_20261116'
    for name, setting in [('current', 'true'), ('paper_code', 'false')]:
        old = json.loads((old_dir / f'native100_terminate_{setting}.json').read_text(encoding='utf-8'))
        for key in ['reward', 'completion']:
            assert math.isclose(reports[name]['summary'][key], old['summary'][key], abs_tol=1e-9)
        checks[name]['previous_aggregate_result_reproduced'] = True

    prefix_audits = {}
    for a, b in [('current', 'paper_code'), ('current', 'relaxed_road_collision_stop'),
                 ('paper_code', 'training_rules')]:
        initial_mismatches, prefix_mismatches = [], []
        max_position_delta = 0.
        for x, y in zip(reports[a]['episodes'], reports[b]['episodes']):
            ix, iy = x['initial'], y['initial']
            same = all(math.isclose(u, v, rel_tol=1e-7, abs_tol=1e-6)
                       for key in ['position', 'velocity'] for u, v in zip(ix[key], iy[key]))
            same &= math.isclose(ix['heading'], iy['heading'], abs_tol=1e-6)
            if not same:
                initial_mismatches.append(x['index'])
            peak = 0.
            # Ignore the final shared transition, where termination rules can differ.
            common = min(len(x['trace']), len(y['trace'])) - 1
            for sx, sy in zip(x['trace'][:common], y['trace'][:common]):
                peak = max(peak, max(abs(u - v) for u, v in zip(sx['position'], sy['position'])))
            max_position_delta = max(max_position_delta, peak)
            if peak > 1e-5:
                prefix_mismatches.append(x['index'])
        prefix_audits[a + '_vs_' + b] = dict(initial_ego_state_mismatch_indices=initial_mismatches,
            shared_nonterminal_position_prefix_mismatch_indices=prefix_mismatches,
            max_component_position_delta_m=max_position_delta)

    episodes = reports['current']['episodes']
    short = [e for e in episodes if e['route_length'] < 2]
    short_road = [e for e in short if e['out_of_road']]
    assert len(short) == 29 and all(e['steps'] == 1 and e['reward'] == 5 for e in short)
    assert len(short_road) == 9
    assert all(e['arrive_dest'] and e['raw_completion'] < -0.1 and
               not any(e['trace'][-1][k] for k in ['sidewalk', 'yellow_line', 'white_line'])
               for e in short_road)
    moving_road = [e for e in episodes if e['route_length'] >= 2 and e['out_of_road']]
    diagnosis = dict(
        scope='Same frozen TD3, RTA off, native scenarios 0..99; raw-data audit covers all 500.',
        experiment_status='Completed bounded 100-scene matrix. Initial 500-scene dynamic request was intentionally stopped after the first 100 saved episodes.',
        model_sha256=model_hash,
        dataset_audit={k: data[k] for k in ['first100', 'remaining400', 'all500']},
        protocol_results={name: {k: r[k] for k in ['summary', 'moving_routes', 'short_routes']}
                          for name, r in reports.items()},
        checks=checks, trajectory_audit=prefix_audits,
        confirmed_short_route_effect=dict(count=29, reward_each=5., steps_each=1,
            mean_completion=summarize(short)['completion'],
            arrival_and_road_with_no_physical_road_contact_indices=[e['index'] for e in short_road],
            reward_difference_moving_stratum_minus_full=reports['current']['moving_routes']['reward'] - reports['current']['summary']['reward'],
            completion_difference_moving_stratum_minus_full=reports['current']['moving_routes']['completion'] - reports['current']['summary']['completion']),
        remaining_real_failures=dict(moving_route_count=71,
            moving_route_road_contact_count=len(moving_road),
            moving_route_road_indices=[e['index'] for e in moving_road],
            moving_route_collision_indices=[e['index'] for e in episodes if e['route_length'] >= 2 and e['collision']]),
        limitations=[
            'Moving-route stratum statistics are diagnostic, not replacement headline scores.',
            'These 100 scenarios were seen in training and are not the paper validation set.',
            'The paper reports 8 training seeds; this is one seed.',
            'Training/evaluation road-rule mismatch also exists in the public upstream script, not only our local code.',
            'Shared trajectory prefixes have numerical differences; aggregate differences are not a bitwise-isolated causal estimate.',
            'Short-scene prevalence and scoring of the original paper validation set remain unverified.',
            'No training, reward-function code/weights, RTA or scenario data were changed. Road-rule switches do affect native reward triggering.'],
        upstream_sources=[
            'https://raw.githubusercontent.com/Yuxin45/Adv-BMT/main/bmt/rl_train/train/train_td3.py',
            'https://arxiv.org/html/2506.09485v2'],
    )
    save(output / 'diagnosis.json', diagnosis)
    print(json.dumps({name: r['summary'] for name, r in reports.items()}, indent=2))
    print('All checkpoint, scenario mapping, dataset integrity and protocol configuration checks passed.')
    print('Trajectory-prefix limitations are explicitly recorded in diagnosis.json.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--worker', choices=[*PROTOCOLS, 'dataset'])
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    output = Path(args.out_dir).resolve()
    if args.summarize_only:
        return finalize(output)
    if args.worker == 'dataset':
        return dataset_audit(output)
    if args.worker:
        return worker(args.worker, args.count, output)
    output.mkdir(parents=True, exist_ok=False)
    save(output / 'manifest.json', dict(created_unix=time.time(), count=args.count,
        model_sha256=digest(MODEL), protocols=PROTOCOLS, script_sha256=digest(__file__),
        purpose='Native training/evaluation diagnosis, not independent validation or a paper replication.'))

    def run(name):
        temporary = output / ('tmp_' + name)
        temporary.mkdir()
        process_env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                           OPENBLAS_NUM_THREADS='1', PYTHONIOENCODING='utf-8',
                           TMP=str(temporary), TEMP=str(temporary))
        with (output / (name + '.log')).open('xb') as stream:
            completed = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()),
                '--worker', name, '--count', str(args.count), '--out-dir', str(output / (name + '.json'))],
                cwd=ROOT, env=process_env, stdout=stream, stderr=subprocess.STDOUT, timeout=1200)
        if completed.returncode:
            raise RuntimeError(f'{name} failed; inspect its diagnostic log')
        return name, json.loads((output / (name + '.json')).read_text(encoding='utf-8'))

    results = {}
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(run, name) for name in ['dataset', *PROTOCOLS]]
        for future in as_completed(futures):
            name, result = future.result()
            results[name] = result if name == 'dataset' else {
                key: result[key] for key in ['summary', 'first100', 'moving_routes',
                                            'first100_moving_routes', 'short_routes']}
            print(name, json.dumps(results[name] if name != 'dataset' else result['all500']), flush=True)
    save(output / 'summary.json', results)


if __name__ == '__main__':
    main()
