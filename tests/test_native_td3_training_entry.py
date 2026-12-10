"""Check native training budget/log isolation without importing GPU dependencies."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


def make_train(tmp_path, trained_steps=None):
    source = Path(__file__).resolve().parents[1]/'bmt/rl_train/train/train_td3.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'train')
    calls, saves, states = [], [], []
    environment = SimpleNamespace(close=lambda: None)
    model = SimpleNamespace(num_timesteps=trained_steps or 0,
        learn=lambda **kw: calls.append(kw), save=lambda path: saves.append(path),
        save_replay_buffer=lambda path: saves.append(path))
    constructor_args = {}

    def constructor(*args, **kwargs):
        constructor_args.update(kwargs)
        return model

    constructor.load = lambda *args, **kwargs: model
    status = SimpleNamespace(write_status=lambda phase, **kw: states.append(phase))
    namespace = dict(Path=Path, set_seed=lambda seed: None,
        DummyVecEnv=lambda factories: environment, create_env=lambda *args: None,
        CheckpointCallback=lambda **kw: kw, NativeTrainingStatusCallback=lambda *a: status,
        CustomizedTD3=constructor, clear_output=lambda: None)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['train'], model, calls, saves, states, constructor_args


@pytest.mark.parametrize('trained,remaining,reset', [(None, 1_000_000, True), (300_000, 700_000, False)])
def test_budget_is_used_once_and_logs_are_isolated(tmp_path, trained, remaining, reset):
    train, model, calls, saves, states, options = make_train(tmp_path, trained)
    train({}, None, load_model_path='prior.zip' if trained else None, seed=0,
          save_path=str(tmp_path), training_steps=1_000_000, lr=1e-4,
          eval_freq=0, num_eval_envs=0, eval_ep=0, wandb_config={})
    assert len(calls) == 1
    assert calls[0]['total_timesteps'] == remaining
    assert calls[0]['reset_num_timesteps'] is reset
    assert (model.tensorboard_log if trained else options['tensorboard_log']) == str(tmp_path/'tensorboard')
    assert saves == [str(tmp_path/'seed_0_final'), str(tmp_path/'seed_0_final_replay_buffer.pkl')]
    assert states == ['saving_final_artifacts', 'completed']


def test_completed_checkpoint_does_not_start_another_budget(tmp_path):
    train, _, calls, _, _, _ = make_train(tmp_path, 1_000_000)
    train({}, None, load_model_path='prior.zip', seed=0, save_path=str(tmp_path),
          training_steps=1_000_000, lr=1e-4, num_eval_envs=0, wandb_config={})
    assert not calls


def test_target_below_loaded_timestep_is_rejected(tmp_path):
    train, _, calls, _, _, _ = make_train(tmp_path, 1_000_001)
    with pytest.raises(ValueError, match='below'):
        train({}, None, load_model_path='prior.zip', seed=0, save_path=str(tmp_path),
              training_steps=1_000_000, lr=1e-4, num_eval_envs=0, wandb_config={})
    assert not calls


@pytest.mark.parametrize('top_down', [False, True])
def test_wrapper_render_options_do_not_leak_into_native_environment(top_down):
    source = Path(__file__).resolve().parents[1]/'bmt/rl_train/train/train_td3.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'create_env')
    received = []
    namespace = dict(ScenarioEnv=lambda config: received.append(config))
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    config = dict(horizon=100, render_training_top_down=top_down,
                  render_training_top_down_interval=1)
    if top_down:
        with pytest.raises(ValueError, match='closed-loop'):
            namespace['create_env'](config)
        assert received == []
    else:
        namespace['create_env'](config)
        assert received == [dict(horizon=100)]
    assert config['render_training_top_down'] is top_down
    assert config['render_training_top_down_interval'] == 1
