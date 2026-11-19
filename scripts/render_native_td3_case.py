"""Render frozen native TD3; optional observation-only short-route continuation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def make_observation_env(data_dir, *, use_render, observe_short_route, remove_pedestrians=False,
                         remove_cyclists=False, crash_vehicle_done=True):
    """Construct an isolated viewer/diagnostic environment, never patch installed MetaDrive."""
    import logging
    from metadrive.envs.scenario_env import ScenarioEnv
    from metadrive.manager.scenario_traffic_manager import ScenarioTrafficManager
    from metadrive.policy.env_input_policy import EnvInputPolicy
    from metadrive.scenario.utils import get_number_of_scenarios

    class FilteredObservationTrafficManager(ScenarioTrafficManager):
        def spawn_pedestrian(self, scenario_id, track):
            # Do not create a physics body, sensor target, render model or replay policy.
            if not remove_pedestrians:
                return super().spawn_pedestrian(scenario_id, track)

        def spawn_cyclist(self, scenario_id, track):
            if not remove_cyclists:
                return super().spawn_cyclist(scenario_id, track)

    class ObservationScenarioEnv(ScenarioEnv):
        def setup_engine(self):
            super().setup_engine()
            if remove_pedestrians or remove_cyclists:
                self.engine.update_manager('traffic_manager', FilteredObservationTrafficManager())

        @staticmethod
        def _is_arrive_destination(vehicle):
            if observe_short_route and vehicle.navigation.reference_trajectory.length < 2:
                return False
            return ScenarioEnv._is_arrive_destination(vehicle)

    return ObservationScenarioEnv(dict(store_map=False, use_render=use_render, manual_control=False,
        show_interface=use_render, show_logo=False, show_fps=use_render, render_pipeline=False,
        window_size=(1280, 720), data_directory=str(data_dir), agent_policy=EnvInputPolicy,
        start_scenario_index=0, num_scenarios=get_number_of_scenarios(str(data_dir)),
        sequential_seed=True, horizon=100, reactive_traffic=False, no_static_vehicles=True,
        no_light=True, crash_vehicle_done=crash_vehicle_done, out_of_route_done=False,
        crash_object_done=False, crash_human_done=False, relax_out_of_road_done=False,
        log_level=logging.CRITICAL))


def live_view(model, env, index, expected, destination, *, autoplay=False, observe_short_route=False,
              remove_pedestrians=False, remove_cyclists=False, playlist=None):
    """Play the actual 3D window at simulation speed, or use manual stepping."""
    import numpy as np

    commands = dict(step=False, reset=False, close=False, toggle=False, next=False, previous=False)
    cases = playlist or [expected]
    case_number = 0
    visited_cases = set()
    expected = cases[case_number]
    index = expected['index']
    observation = None
    done = False
    action = None
    info = {}
    running = autoplay
    finished_at = None
    next_step_at = 0.
    trace = []
    step_seconds = float(env.config['physics_world_step_size']) * int(env.config['decision_repeat'])
    clip_steps = max(1, round(9 / step_seconds))

    def request(name):
        commands[name] = True

    def reset():
        nonlocal observation, done, action, info, running, finished_at, next_step_at, trace, clip_steps
        observation, info = env.reset(seed=index)
        assert env.engine.data_manager.current_scenario_file_name == expected['scenario_file']
        assert env.config['use_render'] is True
        visited_cases.add(index)
        done, action = False, None
        running, finished_at = autoplay, None
        next_step_at = time.monotonic()
        trace = []
        clip_steps = min(max(1, round(9 / step_seconds)),
                         max(1, int(env.engine.data_manager.current_scenario_length) - 1))
        commands['step'] = False
        commands['toggle'] = False
        env.engine.accept('space', request, ['toggle' if autoplay else 'step'])
        env.engine.accept('r', request, ['reset'])
        env.engine.accept('escape', request, ['close'])
        env.engine.accept('n', request, ['next'])
        env.engine.accept('p', request, ['previous'])
        print(f'LIVE_RENDER_READY: scene={index}; case={case_number + 1}/{len(cases)}; '
              f'use_render=True; autoplay={autoplay}; '
              f'observation_only={observe_short_route}; SPACE=pause/resume in autoplay, '
              'N/P=next/previous, R=restart, ESC=close', flush=True)
        save_status()

    def save_status():
        record = dict(pid=os.getpid(), scenario_index=index, scenario_file=expected['scenario_file'],
            case_number=case_number + 1, case_playlist=[e['index'] for e in cases],
            visited_case_indices=sorted(visited_cases),
            use_render=bool(env.config['use_render']), render_mode=env.config['_render_mode'],
            rta_enabled=False, episode_step=int(env.episode_step),
            reference_route_length_m=float(env.agent.navigation.reference_trajectory.length),
            speed_mps=float(env.agent.speed),
            action=None if action is None else np.asarray(action).tolist(), done=done,
            arrive_dest=bool(info.get('arrive_dest', False)),
            autoplay=autoplay, running=running and not done,
            short_route_arrival_bypassed=observe_short_route,
            pedestrians_removed=remove_pedestrians,
            cyclists_removed=remove_cyclists,
            active_pedestrian_count=sum(obj.metadrive_type == 'PEDESTRIAN'
                for obj in env.engine.traffic_manager.spawned_objects.values()),
            active_cyclist_count=sum(obj.metadrive_type == 'CYCLIST'
                for obj in env.engine.traffic_manager.spawned_objects.values()),
            eligible_for_formal_evaluation=not (observe_short_route or remove_pedestrians or remove_cyclists),
            clip_steps=clip_steps, trace=trace,
            controls='SPACE: pause/resume or step; N/P: next/previous; R: restart; ESC: close',
            note='Observation only: short-route arrival disabled; not a formal evaluation.'
                 if observe_short_route else 'Native termination is unchanged.')
        target = destination / 'live_status.json'
        temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps(record, indent=2), encoding='utf-8')
        os.replace(temporary, target)
        # Preserve a completed clip for every scene instead of losing it on playlist advance.
        if done and trace:
            clips = destination / 'completed_clips'
            clips.mkdir(exist_ok=True)
            first = clips / f'scene_{index:03d}_first_complete.json'
            if not first.exists():
                first.write_text(json.dumps(record, indent=2), encoding='utf-8')
            latest = clips / f'scene_{index:03d}_latest_complete.json'
            latest.write_text(json.dumps(record, indent=2), encoding='utf-8')

    reset()
    while not commands['close']:
        auto_next = (autoplay and running and done and finished_at is not None
                     and time.monotonic() - finished_at > (3. if len(cases) > 1 else 1.5))
        if commands['next'] or commands['previous'] or auto_next:
            delta = -1 if commands['previous'] else 1
            commands['next'], commands['previous'] = False, False
            case_number = (case_number + delta) % len(cases)
            expected = cases[case_number]
            index = expected['index']
            reset()
        if commands['reset']:
            commands['reset'] = False
            reset()
        if commands['toggle']:
            commands['toggle'] = False
            running = not running
            next_step_at = time.monotonic()
            save_status()
        automatic_step = autoplay and running and not done and time.monotonic() >= next_step_at
        if commands['step'] or automatic_step:
            commands['step'] = False
            if not done:
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated or (autoplay and env.episode_step >= clip_steps))
                next_step_at = max(next_step_at + step_seconds, time.monotonic())
                trace.append(dict(step=int(env.episode_step),
                    action=np.asarray(action).tolist(), speed_mps=float(env.agent.speed),
                    position=np.asarray(env.agent.position).tolist(), reward=float(reward),
                    terminated=bool(terminated), truncated=bool(truncated),
                    crash=bool(info.get('crash', False)),
                    out_of_road=bool(info.get('out_of_road', False)),
                    raw_route_completion=float(info.get('route_completion', 0.)),
                    route_longitudinal_m=float(env.agent.navigation.current_longitude),
                    route_lateral_m=float(env.agent.navigation.current_lateral),
                    sidewalk_contact=bool(env.agent.crash_sidewalk),
                    yellow_line_contact=bool(env.agent.on_yellow_continuous_line),
                    white_line_contact=bool(env.agent.on_white_continuous_line),
                    crash_vehicle=bool(info.get('crash_vehicle', False)),
                    crash_human=bool(info.get('crash_human', False)),
                    crash_object=bool(info.get('crash_object', False))))
                if done:
                    finished_at = time.monotonic()
                save_status()
                if env.episode_step == 1 or env.episode_step % 10 == 0 or done:
                    print(f'Step={env.episode_step}; throttle={action[1]:+.6f}; '
                          f'speed={env.agent.speed:.6f} m/s; done={done}', flush=True)
        ended_label = 'ENDED - next scene shortly' if len(cases) > 1 else 'ENDED - automatic replay shortly'
        playback = (ended_label if autoplay and running else 'ENDED - press SPACE / N / R') if done else (
            'PLAYING' if running else 'PAUSED - press SPACE')
        env.render(text={
            'Scene / RTA': f'{index} ({case_number + 1}/{len(cases)}) / OFF',
            'Playback': playback,
            'Protocol': 'OBSERVATION ONLY - short-route arrival bypassed' if observe_short_route else 'Native',
            'Pedestrians': 'REMOVED - diagnostic only' if remove_pedestrians else 'Original',
            'Cyclists': 'REMOVED - diagnostic only' if remove_cyclists else 'Original',
            'Step / speed': f'{env.episode_step} / {env.agent.speed:.4f} m/s',
            'TD3 throttle': '-' if action is None else f'{action[1]:+.4f} (negative = brake)',
            'Reference length': f'{env.agent.navigation.reference_trajectory.length:.3f} m',
            'Controls': 'SPACE: pause/resume | N/P: next/previous | R: replay | ESC: close',
        })
        env.engine.taskMgr.step()
        time.sleep(1 / 60)


def case_source(validation_report):
    if validation_report is None:
        data = ROOT / 'Baseline Scenarios/scenarionet_waymo_training_500'
        checkpoint = ROOT / 'training_runs/td3_waymo_native_1m_20261116_seed0_fg/seed_0_final.zip'
        path = ROOT / 'analysis_outputs/native_td3_diagnosis_20261118/current.json'
        audit = json.loads(path.read_text(encoding='utf-8'))
        return data, checkpoint, path, audit['model_sha256'], audit['episodes'], True

    path = validation_report.resolve(strict=True)
    audit = json.loads(path.read_text(encoding='utf-8'))
    if audit['rta_enabled'] or not audit['short_routes_retained']:
        raise ValueError('Expected the full native validation report with RTA off')
    data = Path(audit['data_dir']).resolve(strict=True)
    manifest_path = Path(audit['selection_manifest']).resolve(strict=True)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest_path.parent != data or manifest['source']['split'] != 'validation':
        raise ValueError('Validation report does not match its dataset manifest')
    entries = manifest['scenarios']
    episodes = audit['episodes']
    if len(entries) != len(episodes):
        raise ValueError('Validation report and manifest contain different numbers of scenarios')
    cases = []
    for index, (entry, episode) in enumerate(zip(entries, episodes)):
        if episode['scenario_index'] != index or episode['scenario_id'] != entry['scenario_id']:
            raise ValueError(f'Validation scene membership mismatch at index {index}')
        cases.append(dict(index=index, scenario_id=entry['scenario_id'], scenario_file=entry['file'],
                          route_length=episode['reference_route_length']))
    return (data, Path(audit['checkpoint']), path, audit['checkpoint_sha256'], cases,
            audit['environment_config']['crash_vehicle_done'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument('--scenario-index', type=int, default=17)
    selector.add_argument('--scenario-indices', type=int, nargs='+', help='Playlist of short-route case indices')
    selector.add_argument('--sample-short', type=int, help='Randomly sample this many short-route cases')
    parser.add_argument('--seed', type=int, default=0, help='Sampling seed for --sample-short')
    parser.add_argument('--validation-report', type=Path, help='Use a new validation cohort for live playback')
    parser.add_argument('--output', required=True)
    parser.add_argument('--live', action='store_true', help='Open a real use_render=True 3D window')
    parser.add_argument('--autoplay', action='store_true', help='Automatically play at real-time speed and repeat')
    parser.add_argument('--observe-short-route', action='store_true',
                        help='Observation only: bypass short-route arrival, never use these metrics for evaluation')
    parser.add_argument('--no-pedestrians', action='store_true',
                        help='Diagnostic only: omit all pedestrian actors, leave scenario files unchanged')
    parser.add_argument('--no-cyclists', action='store_true',
                        help='Diagnostic only: omit all cyclist actors, leave scenario files unchanged')
    args = parser.parse_args()
    if (args.autoplay or args.observe_short_route) and not args.live:
        parser.error('--autoplay and --observe-short-route require --live')
    if args.scenario_indices and not args.live:
        parser.error('--scenario-indices requires --live')
    if (args.validation_report or args.sample_short is not None) and not args.live:
        parser.error('--validation-report and --sample-short require --live')
    if (args.no_pedestrians or args.no_cyclists) and not (args.live and args.observe_short_route):
        parser.error('Actor removal requires --live --observe-short-route (diagnostic only)')
    data_dir, checkpoint, audit_path, model_hash, cases, crash_vehicle_done = case_source(args.validation_report)
    lookup = {e['index']: e for e in cases if e['route_length'] is not None and e['route_length'] < 2}
    if args.sample_short is not None:
        if not 0 < args.sample_short <= len(lookup):
            parser.error(f'Can only sample between 1 and {len(lookup)} short-route cases')
        indices = random.Random(args.seed).sample(sorted(lookup), args.sample_short)
    else:
        indices = args.scenario_indices or [args.scenario_index]
    if any(index not in lookup for index in indices):
        parser.error('Selected case is not one of the short-route cases')
    selected = [lookup[index] for index in indices]
    expected = selected[0]
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if checkpoint_hash != model_hash:
        raise ValueError('Checkpoint does not match the evaluation')
    destination = (ROOT / args.output).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    temporary = destination / 'tmp'
    temporary.mkdir()
    os.environ.update(TMP=str(temporary), TEMP=str(temporary), OMP_NUM_THREADS='1',
                      MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    sys.path.insert(0, str(ROOT))

    import numpy as np
    import torch
    from PIL import Image
    from eval_td3_policy import build_eval_env, load_td3_model

    torch.set_num_threads(1)
    model = load_td3_model(checkpoint, 'cpu')
    if args.live:
        (destination / 'case_selection.json').write_text(json.dumps(dict(
            indices=indices, cases=[dict(index=e['index'], filename=e['scenario_file'],
                                        scenario_id=e.get('scenario_id'),
                                        reference_route_length_m=e['route_length']) for e in selected],
            data_dir=str(data_dir), source_report=str(audit_path), short_case_pool_size=len(lookup),
            sampling_seed=args.seed if args.sample_short is not None else None,
            checkpoint_sha256=checkpoint_hash, rta_enabled=False,
            pedestrians_removed=args.no_pedestrians, cyclists_removed=args.no_cyclists,
            short_route_arrival_bypassed=args.observe_short_route,
            eligible_for_formal_evaluation=not args.observe_short_route), indent=2), encoding='utf-8')
        # Rendering must be enabled at construction so MetaDrive creates its main camera.
        env = make_observation_env(data_dir, use_render=True, observe_short_route=args.observe_short_route,
                                   remove_pedestrians=args.no_pedestrians, remove_cyclists=args.no_cyclists,
                                   crash_vehicle_done=crash_vehicle_done)
    else:
        env, _ = build_eval_env(data_dir, 100)

    def frame(path, text):
        position = np.asarray(env.agent.position).copy()
        step = env.episode_step
        pixels = env.render(mode='top_down', window=False, semantic_map=False,
                            target_agent_heading_up=True, film_size=(4000, 4000),
                            screen_size=(1100, 900), scaling=10,
                            num_stack=1, text=text)
        assert env.episode_step == step
        assert np.array_equal(np.asarray(env.agent.position), position)
        Image.fromarray(pixels).save(path)

    try:
        if args.live:
            return live_view(model, env, args.scenario_index, expected, destination,
                             autoplay=args.autoplay, observe_short_route=args.observe_short_route,
                             remove_pedestrians=args.no_pedestrians, remove_cyclists=args.no_cyclists,
                             playlist=selected)
        observation, _ = env.reset(seed=args.scenario_index)
        assert env.engine.data_manager.current_scenario_file_name == expected['scenario_file']
        route = float(env.agent.navigation.reference_trajectory.length)
        assert np.isclose(route, expected['route_length'])
        initial_position = np.asarray(env.agent.position).copy()
        initial_speed = float(env.agent.speed)
        action, _ = model.predict(observation, deterministic=True)
        frame(destination / 'initial.png', {
            'Scene': args.scenario_index, 'RTA': 'OFF', 'Step': 0,
            'Reference length': f'{route:.3f} m',
            'TD3 steer / throttle': f'{action[0]:+.3f} / {action[1]:+.3f}',
            'Speed': f'{initial_speed:.4f} m/s',
        })
        _, reward, terminated, truncated, info = env.step(action)
        assert terminated or truncated
        frame(destination / 'after_first_step.png', {
            'Scene': args.scenario_index, 'RTA': 'OFF', 'Step': 1,
            'TD3 throttle': f'{action[1]:+.3f} (negative = brake)',
            'Speed': f'{env.agent.speed:.4f} m/s',
            'Arrival / reward': f'{info["arrive_dest"]} / {reward:.1f}',
            'Completion': f'{info["route_completion"] * 100:.4f} %',
        })
        record = dict(scenario_index=args.scenario_index,
            scenario_file=expected['scenario_file'], checkpoint=str(checkpoint),
            checkpoint_sha256=checkpoint_hash, rta_enabled=False,
            reference_route_length_m=route, initial_speed_mps=initial_speed,
            td3_action=np.asarray(action).tolist(),
            previous_audit_action=expected['trace'][0]['action'],
            after_first_step_speed_mps=float(env.agent.speed),
            displacement_m=float(np.linalg.norm(np.asarray(env.agent.position) - initial_position)),
            terminated=bool(terminated), truncated=bool(truncated),
            arrive_dest=bool(info['arrive_dest']), reward=float(reward),
            raw_route_completion=float(info['route_completion']),
            note='Native termination preserved. Only initial and first-step frames are shown; no continuation after done.',
            images=['initial.png', 'after_first_step.png'])
        (destination / 'metadata.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
        print(json.dumps(record, indent=2), flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
