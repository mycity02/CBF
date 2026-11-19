"""Identify stationary braking in native TD3 short-route observation rollouts."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

from render_native_td3_case import ROOT, case_source, make_observation_env


BRAKE = -0.01
MAX_SPEED = 0.5  # m/s
MAX_DISPLACEMENT = 0.5  # m from the starting position
MIN_DURATION = 1.0  # s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    data, checkpoint, report, model_hash, cases, crash_vehicle_done = case_source(args.validation_report)
    cases = [case for case in cases if case['route_length'] is not None and case['route_length'] < 2.0]
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != model_hash:
        raise ValueError('Checkpoint does not match the validation report')

    sys.path.insert(0, str(ROOT))
    import torch
    from eval_td3_policy import load_td3_model
    from bmt.runtime_assurance.metrics import control_step_seconds, ego_speed_mps

    torch.set_num_threads(1)
    model = load_td3_model(checkpoint, 'cpu')
    env = make_observation_env(data, use_render=False, observe_short_route=True,
                               crash_vehicle_done=crash_vehicle_done)
    items = []
    try:
        dt = control_step_seconds(env)
        min_steps = math.ceil(MIN_DURATION / dt - 1e-9)
        for case in cases:
            index = case['index']
            obs, _ = env.reset(seed=index)
            manager = env.engine.data_manager
            if manager.current_scenario_id != case['scenario_id']:
                raise RuntimeError(f'Scenario ID mismatch at index {index}')
            origin = tuple(env.agent.position[:2])
            initial_speed = ego_speed_mps(env)
            max_steps = min(round(9 / dt), int(manager.current_scenario_length) - 1)
            rows = []
            for step in range(1, max_steps + 1):
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                rows.append(dict(step=step, throttle=float(action[1]), speed_mps=ego_speed_mps(env),
                                 displacement_m=math.dist(origin, env.agent.position[:2]),
                                 terminated=bool(terminated), truncated=bool(truncated),
                                 out_of_road=bool(info.get('out_of_road', False)),
                                 crash=bool(info.get('crash', False))))
                if terminated or truncated:
                    break
            prefix = 0
            if initial_speed <= MAX_SPEED:
                for row in rows:
                    if (row['throttle'] >= BRAKE or row['speed_mps'] > MAX_SPEED or
                            row['displacement_m'] > MAX_DISPLACEMENT):
                        break
                    prefix += 1
            stats = dict(index=index, scenario_id=case['scenario_id'], route_length_m=case['route_length'],
                         initial_speed_mps=initial_speed, steps=len(rows), first_throttle=rows[0]['throttle'],
                         first_speed_mps=rows[0]['speed_mps'], brake_steps=sum(r['throttle'] < BRAKE for r in rows),
                         stationary_brake_prefix_steps=prefix, stationary_brake_prefix_s=prefix * dt,
                         sustained_initial_brake=prefix >= min_steps, braked_in_place_entire_clip=prefix == len(rows),
                         moved_after_start=any(r['speed_mps'] > MAX_SPEED or r['displacement_m'] > MAX_DISPLACEMENT
                                               for r in rows),
                         max_speed_mps=max(r['speed_mps'] for r in rows),
                         max_displacement_m=max(r['displacement_m'] for r in rows),
                         ended_early=len(rows) < max_steps, final_out_of_road=rows[-1]['out_of_road'])
            items.append(dict(**stats, trace=rows))
            print(json.dumps(stats, allow_nan=False), flush=True)
    finally:
        env.close()

    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(dict(validation_report=str(report), checkpoint_sha256=model_hash,
                       rta_enabled=False, short_route_arrival_bypassed=True, observation_only=True,
                       control_step_seconds=dt, definition=dict(throttle_below=BRAKE, max_speed_mps=MAX_SPEED,
                           max_displacement_m=MAX_DISPLACEMENT, min_duration_s=MIN_DURATION), cases=items),
                  stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
