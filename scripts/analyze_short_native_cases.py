"""Persist detailed, fresh-process diagnostics for the five short-route preview cases."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
INDICES = [6, 10, 11, 13, 18]
DATA = ROOT / 'Baseline Scenarios/scenarionet_waymo_training_500'
MODEL = ROOT / 'training_runs/td3_waymo_native_1m_20261116_seed0_fg/seed_0_final.zip'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding='utf-8')


def termination_reasons(last):
    reasons = []
    physical = any(last[k] for k in ['sidewalk_contact', 'yellow_line_contact', 'white_line_contact'])
    if physical:
        reasons.append('physical_road_boundary_contact')
    if last['raw_route_completion'] < -0.1:
        reasons.append('negative_reference_progress')
    for key in ['crash_vehicle', 'crash_human', 'crash_object', 'crash_building']:
        if last[key]:
            reasons.append(key)
    if last['truncated']:
        reasons.append('native_time_limit')
    if not last['terminated'] and not last['truncated']:
        reasons.append('observation_clip_limit')
    return reasons


def worker(index, output):
    sys.path.insert(0, str(ROOT))
    import math
    import numpy as np
    import torch
    from eval_td3_policy import load_td3_model
    from scripts.render_native_td3_case import make_observation_env

    torch.set_num_threads(1)
    model = load_td3_model(MODEL, 'cpu')
    env = make_observation_env(DATA, use_render=False, observe_short_route=True)

    def snapshot(info):
        ego = env.agent
        nav = ego.navigation
        state = dict(position=np.asarray(ego.position).tolist(),
            velocity=np.asarray(ego.velocity).tolist(), heading=float(ego.heading_theta),
            speed_mps=float(np.linalg.norm(np.asarray(ego.velocity)[:2])),
            raw_route_completion=float(info.get('route_completion', nav.route_completion)),
            route_longitudinal_m=float(nav.current_longitude),
            route_lateral_m=float(nav.current_lateral),
            sidewalk_contact=bool(ego.crash_sidewalk),
            yellow_line_contact=bool(ego.on_yellow_continuous_line),
            white_line_contact=bool(ego.on_white_continuous_line),
            out_of_road=bool(info.get('out_of_road', False)),
            crash=bool(info.get('crash', False)))
        for key in ['crash_vehicle', 'crash_human', 'crash_object', 'crash_building']:
            state[key] = bool(info.get(key, False))
        observation = env.observations['default_agent']
        detected = getattr(observation, 'detected_objects', None)
        detected_names = {obj.name for obj in detected} if detected is not None else set()
        manager = env.engine.traffic_manager
        actors = []
        for obj in manager.spawned_objects.values():
            position = np.asarray(obj.position)
            distance = float(np.linalg.norm(position[:2] - np.asarray(ego.position)[:2]))
            if distance > 25:
                continue
            ahead, lateral = ego.convert_to_local_coordinates(position[:2], ego.position)
            actors.append(dict(id=manager.obj_id_to_scenario_id[obj.name], type=obj.metadrive_type,
                distance_m=distance, ahead_m=float(ahead), lateral_m=float(lateral),
                speed_mps=float(np.linalg.norm(np.asarray(obj.velocity)[:2])),
                lidar_detected=obj.name in detected_names))
        state['nearby_actors'] = sorted(actors, key=lambda x: x['distance_m'])
        return state

    try:
        observation, info = env.reset(seed=index)
        initial = snapshot(info)
        scenario = env.engine.data_manager.current_scenario
        filename = env.engine.data_manager.current_scenario_file_name
        path = DATA / filename
        gt = scenario.get_sdc_track()['state']
        valid = np.asarray(gt['valid'], dtype=bool)
        xy = np.asarray(gt['position'])[:, :2]
        speeds = np.linalg.norm(np.asarray(gt['velocity'])[:, :2], axis=1)
        intervals = valid[1:] & valid[:-1]
        route_length = float(env.agent.navigation.reference_trajectory.length)
        assert route_length < 2
        source = dict(valid_frames=int(valid.sum()),
            raw_distance_m=float(np.linalg.norm(np.diff(xy, axis=0), axis=1)[intervals].sum()),
            displacement_m=float(np.linalg.norm(xy[-1] - xy[0])),
            initial_speed_mps=float(speeds[0]), final_speed_mps=float(speeds[-1]),
            max_speed_mps=float(speeds[valid].max()),
            frames_below_0_5_mps=int((valid & (speeds < .5)).sum()),
            speed_samples=[dict(frame=i, speed_mps=float(speeds[i])) for i in [0, 10, 30, 60, 90]
                           if i < len(speeds)])
        trace = []
        distance = 0.
        previous = np.asarray(env.agent.position).copy()
        for step in range(1, min(90, int(scenario['length']) - 1) + 1):
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            state = snapshot(info)
            position = np.asarray(env.agent.position).copy()
            distance += float(np.linalg.norm(position - previous))
            previous = position
            trace.append(dict(step=step, action=np.asarray(action).tolist(), reward=float(reward),
                              terminated=bool(terminated), truncated=bool(truncated), **state))
            if terminated or truncated:
                break
        last = trace[-1]
        summary = dict(scene=index, route_length_m=route_length,
            first_throttle=trace[0]['action'][1], steps=len(trace), duration_seconds=len(trace) * .1,
            brake_steps=sum(t['action'][1] < -.001 for t in trace),
            average_speed_mps=sum(t['speed_mps'] for t in trace) / len(trace),
            max_speed_mps=max(t['speed_mps'] for t in trace), traveled_distance_m=distance,
            displacement_m=float(np.linalg.norm(previous - np.asarray(initial['position']))),
            final_route_longitudinal_m=last['route_longitudinal_m'],
            final_raw_route_completion=last['raw_route_completion'],
            final_lateral_m=last['route_lateral_m'],
            physical_road_contact=any(last[k] for k in ['sidewalk_contact', 'yellow_line_contact', 'white_line_contact']),
            any_collision=any(t['crash'] for t in trace), final_out_of_road=last['out_of_road'],
            termination_reasons=termination_reasons(last),
            initial_nearest_actors=initial['nearby_actors'][:5], original_ego=source)
        audit = json.loads((ROOT / 'analysis_outputs/native_td3_diagnosis_20261118/current.json').read_text(encoding='utf-8'))
        original_run = next(e for e in audit['episodes'] if e['index'] == index)
        assert filename == original_run['scenario_file']
        assert np.allclose(trace[0]['action'], original_run['trace'][0]['action'], atol=1e-5, rtol=0)
        assert digest(MODEL) == audit['model_sha256']
        result = dict(scenario_index=index, scenario_file=filename, source_sha256=digest(path),
            checkpoint_sha256=digest(MODEL), rta_enabled=False, original_actors_preserved=True,
            short_route_arrival_bypassed=True, other_termination_rules_preserved=True,
            eligible_for_formal_evaluation=False, initial_state=initial, summary=summary, trace=trace,
            original_unmodified_evaluation={k: original_run[k] for k in
                ['steps', 'reward', 'completion', 'arrive_dest', 'out_of_road', 'collision']},
            limitation='Fresh physics-only replay, not the exact prior GUI trajectory. Forced continuation beyond a near-zero reference route is diagnostic only.')
        save(output, result)
        print(json.dumps(summary), flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--worker-index', type=int, choices=INDICES)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if args.worker_index is not None:
        return worker(args.worker_index, output)
    output.mkdir(parents=True, exist_ok=False)
    save(output / 'manifest.json', dict(indices=INDICES, repeats_per_case=2, rta_enabled=False,
        model_sha256=digest(MODEL), original_actors_preserved=True,
        short_route_arrival_bypassed=True, eligible_for_formal_evaluation=False,
        note='Five predetermined short-route cases, fresh process per repeat. No scene or model files changed.'))

    def run(index, repeat):
        name = f'scene_{index:03d}_repeat_{repeat}'
        temporary = output / ('tmp_' + name)
        temporary.mkdir()
        environment = dict(os.environ, TMP=str(temporary), TEMP=str(temporary),
            OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONIOENCODING='utf-8')
        with (output / (name + '.log')).open('xb') as log:
            result = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()),
                '--worker-index', str(index), '--output', str(output / (name + '.json'))],
                cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT, timeout=180)
        if result.returncode:
            raise RuntimeError(f'{name} failed; see its log')
        report = json.loads((output / (name + '.json')).read_text(encoding='utf-8'))
        print(name, json.dumps(report['summary']), flush=True)
        return index, repeat, report

    results = {}
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(run, index, repeat) for index in INDICES for repeat in range(2)]
        for future in as_completed(futures):
            index, repeat, report = future.result()
            results.setdefault(index, {})[repeat] = report
    summary = dict(eligible_for_formal_evaluation=False, original_actors_preserved=True, cases={})
    for index in INDICES:
        a, b = results[index][0], results[index][1]
        summary['cases'][index] = dict(summary=a['summary'],
            repeated_summary_identical=a['summary'] == b['summary'],
            repeated_trace_identical=a['trace'] == b['trace'],
            original_evaluation=a['original_unmodified_evaluation'])
    save(output / 'summary.json', summary)


if __name__ == '__main__':
    main()
