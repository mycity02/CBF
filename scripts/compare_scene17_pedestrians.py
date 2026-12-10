"""Fresh-process pedestrian ablation on one native scene. Not a formal evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Baseline Scenarios/scenarionet_waymo_training_500'
SCENARIO = DATA / 'sd_waymo_v1.2_6475c53c59bdac31.pkl'
MODEL = ROOT / 'training_runs/td3_waymo_native_1m_20261116_seed0_fg/seed_0_final.zip'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding='utf-8')


def worker(remove_pedestrians, output, remove_cyclists=False):
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import torch
    from eval_td3_policy import load_td3_model
    from scripts.render_native_td3_case import make_observation_env

    torch.set_num_threads(1)
    model = load_td3_model(MODEL, 'cpu')
    env = make_observation_env(DATA, use_render=False, observe_short_route=True,
                               remove_pedestrians=remove_pedestrians, remove_cyclists=remove_cyclists)

    def traffic_snapshot():
        manager = env.engine.traffic_manager
        records = []
        for obj in manager.spawned_objects.values():
            records.append(dict(scenario_id=manager.obj_id_to_scenario_id[obj.name],
                type=obj.metadrive_type, position=np.asarray(obj.position).tolist(),
                velocity=np.asarray(obj.velocity).tolist(), heading=float(obj.heading_theta)))
        return sorted(records, key=lambda x: x['scenario_id'])

    try:
        observation, _ = env.reset(seed=17)
        assert env.engine.data_manager.current_scenario_file_name == SCENARIO.name
        initial = dict(position=np.asarray(env.agent.position).tolist(),
            velocity=np.asarray(env.agent.velocity).tolist(), heading=float(env.agent.heading_theta),
            traffic=traffic_snapshot())
        initial_observation = np.asarray(observation).tolist()
        assert env.agent.navigation.reference_trajectory.length < 2
        traces = []
        initial_position = np.asarray(env.agent.position).copy()
        previous_position = initial_position.copy()
        distance = 0.
        collision = False
        for step in range(1, 91):
            action, _ = model.predict(observation, deterministic=True)
            observation, _, terminated, truncated, info = env.step(action)
            position = np.asarray(env.agent.position).copy()
            distance += float(np.linalg.norm(position - previous_position))
            previous_position = position
            traffic = traffic_snapshot()
            ped_count = sum(x['type'] == 'PEDESTRIAN' for x in traffic)
            if remove_pedestrians:
                assert ped_count == 0, 'Pedestrian removal failed'
            cyclist_count = sum(x['type'] == 'CYCLIST' for x in traffic)
            if remove_cyclists:
                assert cyclist_count == 0, 'Cyclist removal failed'
            collision |= bool(info['crash'])
            traces.append(dict(step=step, action=np.asarray(action).tolist(), position=position.tolist(),
                speed_mps=float(env.agent.speed), pedestrian_count=ped_count,
                cyclist_count=cyclist_count,
                vehicle_count=sum(x['type'] == 'VEHICLE' for x in traffic),
                crash=bool(info['crash']), out_of_road=bool(info['out_of_road'])))
            if terminated or truncated:
                break
        n = len(traces)
        result = dict(scenario_index=17, scenario_file=SCENARIO.name,
            scenario_sha256=digest(SCENARIO), model_sha256=digest(MODEL),
            rta_enabled=False, pedestrians_removed=remove_pedestrians,
            cyclists_removed=remove_cyclists,
            short_route_arrival_bypassed=True, eligible_for_formal_evaluation=False,
            environment_config=json.loads(json.dumps(env.config.get_dict(), default=repr)),
            initial_state=initial, initial_observation=initial_observation,
            reference_route_length_m=float(env.agent.navigation.reference_trajectory.length),
            summary=dict(steps=n, duration_seconds=n * .1,
                first_throttle=traces[0]['action'][1],
                brake_steps=sum(t['action'][1] < -.001 for t in traces),
                strong_brake_steps=sum(t['action'][1] <= -.5 for t in traces),
                average_speed_mps=sum(t['speed_mps'] for t in traces) / n,
                max_speed_mps=max(t['speed_mps'] for t in traces),
                final_speed_mps=traces[-1]['speed_mps'],
                traveled_distance_m=distance,
                displacement_m=float(np.linalg.norm(previous_position - initial_position)),
                collision=collision, out_of_road=bool(info['out_of_road']),
                terminated=bool(terminated), truncated=bool(truncated)), traces=traces)
        save(output, result)
        print(json.dumps(result['summary']), flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--worker', choices=['original', 'removed', 'removed_vru'])
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if args.worker:
        return worker(args.worker != 'original', output, remove_cyclists=args.worker == 'removed_vru')
    output.mkdir(parents=True, exist_ok=False)
    model_hash, scenario_hash = digest(MODEL), digest(SCENARIO)
    save(output / 'manifest.json', dict(model=str(MODEL), model_sha256=model_hash,
        scenario=str(SCENARIO), scenario_sha256=scenario_hash, repeats_per_arm=3,
        scene_index=17, max_steps=90, short_route_arrival_bypassed=True,
        rta_enabled=False, eligible_for_formal_evaluation=False,
        note='Three arms: original, pedestrians removed, pedestrians and cyclists removed. Fresh process per repeat.'))

    def run(arm, repeat):
        stem = f'{arm}_{repeat}'
        temporary = output / ('tmp_' + stem)
        temporary.mkdir()
        process_env = dict(os.environ, TMP=str(temporary), TEMP=str(temporary),
            OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONIOENCODING='utf-8')
        with (output / (stem + '.log')).open('xb') as log:
            result = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()),
                '--worker', arm, '--output', str(output / (stem + '.json'))],
                cwd=ROOT, env=process_env, stdout=log, stderr=subprocess.STDOUT, timeout=180)
        if result.returncode:
            raise RuntimeError(f'{stem} failed; see its log')
        report = json.loads((output / (stem + '.json')).read_text(encoding='utf-8'))
        assert report['model_sha256'] == model_hash and report['scenario_sha256'] == scenario_hash
        print(stem, json.dumps(report['summary']), flush=True)
        return stem, report

    reports = {}
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(run, arm, repeat) for repeat in range(3)
                   for arm in ['original', 'removed', 'removed_vru']]
        for future in as_completed(futures):
            stem, report = future.result()
            reports[stem] = report

    def near(a, b):
        if isinstance(a, (int, float)):
            return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(near(a[k], b[k]) for k in a)
        if isinstance(a, list):
            return len(a) == len(b) and all(near(x, y) for x, y in zip(a, b))
        return a == b

    checks = []
    for repeat in range(3):
        original = reports[f'original_{repeat}']
        for arm in ['removed', 'removed_vru']:
            removed = reports[f'{arm}_{repeat}']
            assert original['environment_config'] == removed['environment_config']
            xo, xr = original['initial_state'], removed['initial_state']
            for key in ['position', 'velocity', 'heading']:
                assert near(xo[key], xr[key]), f'Initial ego state mismatch: {key}'
            omitted_types = {'PEDESTRIAN', 'CYCLIST'} if arm == 'removed_vru' else {'PEDESTRIAN'}
            expected_traffic = [t for t in xo['traffic'] if t['type'] not in omitted_types]
            assert near(expected_traffic, xr['traffic']), 'Retained traffic initial states changed'
            initial_peds = sum(t['type'] == 'PEDESTRIAN' for t in xo['traffic'])
            assert initial_peds > 0
            checks.append(dict(repeat=repeat, arm=arm, same_initial_ego_and_retained_traffic=True,
                original_initial_pedestrians=initial_peds, removed_initial_pedestrians=0,
                original_initial_cyclists=sum(t['type'] == 'CYCLIST' for t in xo['traffic']),
                remaining_initial_cyclists=sum(t['type'] == 'CYCLIST' for t in xr['traffic'])))
    assert digest(MODEL) == model_hash and digest(SCENARIO) == scenario_hash
    save(output / 'summary.json', dict(
        experiment='Scene 17, no RTA, observation-only 9-second pedestrian and cyclist ablation',
        eligible_for_formal_evaluation=False, checkpoint_and_data_unchanged=True,
        paired_initial_state_checks=checks,
        results={name: r['summary'] for name, r in sorted(reports.items())},
        limitation='One scene only; long-horizon floating-point differences may amplify.'))


if __name__ == '__main__':
    main()
