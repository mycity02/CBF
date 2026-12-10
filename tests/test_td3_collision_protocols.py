import ast
import importlib.util
import logging
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_eval_environment_default_is_unchanged_and_only_one_flag_differs():
    tree = ast.parse((ROOT/'eval_td3_policy.py').read_text(encoding='utf-8'))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'build_eval_env')
    received = []
    namespace = dict(get_number_of_scenarios=lambda path: 100, logging=logging,
        EnvInputPolicy='input_policy', ScenarioEnv=lambda config: received.append(config))
    exec(compile(ast.Module(body=[function], type_ignores=[]), 'build_eval_env', 'exec'), namespace)
    namespace['build_eval_env'](Path('scenes'), 100)
    namespace['build_eval_env'](Path('scenes'), 100, crash_vehicle_done=False)
    a, b = received
    assert a.pop('crash_vehicle_done') is True
    assert b.pop('crash_vehicle_done') is False
    assert a == b


def module():
    spec = importlib.util.spec_from_file_location('protocol_test_module', ROOT/'scripts/compare_td3_collision_protocols.py')
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_earlier_collision_is_not_erased_by_a_clear_final_frame_or_arrival():
    report = dict(summary=dict(reward=1., completion=1., avg_length=10., avg_speed_mps=5.,
        degenerate_scenario_count=0, termination_counts={'success': 1}),
        episodes=[dict(collision=True, crash=False, out_of_road=False, arrive_dest=True,
            protocol_audit=dict(any_vehicle_collision=True, final_vehicle_collision=False))])
    s = module().pack(report)
    assert s['any_episode_collision_rate'] == 1.
    assert s['final_frame_collision_rate'] == 0.
    assert s['arrival_rate'] == 1.
    assert s['clean_arrival_rate'] == 0.
    assert s['collision_then_arrival_count'] == 1
    assert s['earlier_collision_but_final_frame_clear_count'] == 1


def test_prefix_tolerance_does_not_ignore_collision_flags():
    helper = module()
    assert helper.close_values([1.0, 2.], [1.0000001, 2.])
    assert not helper.close_values(dict(crash=True), dict(crash=False))
