"""Run an RTA plug-in against exactly the scenes and protocol of a frozen TD3 evaluation."""

import argparse
import json
import math
from pathlib import Path
import sys

from evaluate_waymo_holdout import CheckedScenarios, ROOT
from summarize_native_dynamic_subset import digest, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--rta-config', type=Path, required=True)
    parser.add_argument('--rta-plugin', default='fsm_hocbf_qp')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    baseline_path, config_path = (p.resolve(strict=True) for p in (args.baseline, args.rta_config))
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    baseline_hash = digest(baseline_path)
    baseline = json.loads(baseline_path.read_text(encoding='utf-8'))
    if baseline['rta_enabled'] or not baseline['deterministic'] or baseline['device'] != 'cpu':
        raise ValueError('Expected the frozen deterministic CPU baseline with RTA off')

    old_episodes = baseline['episodes']
    ids = [e['scenario_id'] for e in old_episodes]
    data = Path(baseline['data_dir']).resolve(strict=True)
    manifest_path = Path(baseline['selection_manifest']).resolve(strict=True)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (manifest_path.parent != data or len(set(ids)) != 100
            or ids != [e['scenario_id'] for e in manifest['scenarios']]
            or [e['scenario_index'] for e in old_episodes] != list(range(100))):
        raise ValueError('Expected the same ordered 100 scenes in the baseline and manifest')
    hashes = baseline['input_file_sha256']
    if any(digest(data / name) != sha for name, sha in hashes.items()):
        raise ValueError('Dataset has changed since the baseline run')
    checkpoint = Path(baseline['checkpoint']).resolve(strict=True)
    model_hash = digest(checkpoint)
    if model_hash != baseline['checkpoint_sha256']:
        raise ValueError('Checkpoint has changed since the baseline run')
    implementation_files = (list((ROOT / 'bmt/runtime_assurance').glob('*.py'))
                            + [ROOT / 'eval_td3_policy.py', ROOT / 'eval_td3_policy_rta.py', Path(__file__)])
    config_hash = digest(config_path)
    source_hashes = {p: digest(p) for p in implementation_files}

    sys.path.insert(0, str(ROOT))
    import torch
    from eval_td3_policy import build_eval_env, load_td3_model
    from eval_td3_policy_rta import build_rta_plugin, evaluate

    torch.set_num_threads(1)
    model = load_td3_model(checkpoint, 'cpu')
    plugin = build_rta_plugin(args.rta_plugin, str(config_path))
    if plugin is None:
        raise ValueError('Paired RTA evaluation requires an enabled plug-in')
    rta_config = plugin.describe()
    env_config = baseline['environment_config']
    env, count = build_eval_env(data, horizon=env_config['horizon'], start_index=0,
                                crash_vehicle_done=env_config['crash_vehicle_done'])
    checked = CheckedScenarios(env, ids)
    try:
        config = json.loads(json.dumps(env.config.get_dict(), default=repr))
        if count != len(ids) or config != env_config:
            changed = [k for k in config.keys() | env_config.keys() if config.get(k) != env_config.get(k)]
            raise ValueError(f'Environment differs from baseline: {count=}, {changed=}')
        print(f'Evaluating {count} paired scenarios with {args.rta_plugin}', flush=True)
        summary, episodes = evaluate(model, checked, count, 0, count, True, plugin)
    finally:
        env.close()
    if checked.resets != ids or len(episodes) != len(ids) or not summary['rta_enabled']:
        raise RuntimeError('Incomplete RTA replay or scenario order mismatch')
    if (digest(baseline_path) != baseline_hash or digest(checkpoint) != model_hash or digest(config_path) != config_hash
            or any(digest(data / name) != sha for name, sha in hashes.items())
            or any(digest(p) != sha for p, sha in source_hashes.items())):
        raise RuntimeError('An evaluation input changed during replay')

    for old, new in zip(old_episodes, episodes):
        if (old['scenario_index'] != new['scenario_index']
                or not math.isclose(old['reference_route_length'], new['reference_route_length'], rel_tol=1e-6)
                or old['control_step_seconds'] != new['control_step_seconds']):
            raise RuntimeError('Paired route or timestep differs from the baseline')
        new['scenario_id'] = old['scenario_id']

    def groups(rows):
        short = [e for e in rows if e['reference_route_length'] < 2]
        remaining = [e for e in rows if e['reference_route_length'] >= 2]
        return dict(all=summarize(rows), reference_lt_2m=summarize(short) if short else None,
                    reference_ge_2m=summarize(remaining) if remaining else None,
                    first_collision_rear=sum(e['collision_source'] == 'rear' for e in rows))

    transitions = {}
    for field in ('collision', 'crash', 'out_of_road', 'arrive_dest'):
        transitions[field] = dict(baseline_only=[a['scenario_index'] for a, b in zip(old_episodes, episodes)
                                                  if a[field] and not b[field]],
                                  rta_only=[b['scenario_index'] for a, b in zip(old_episodes, episodes)
                                            if b[field] and not a[field]])
    comparison = dict(no_rta=groups(old_episodes), rta=groups(episodes), event_transitions=transitions)
    total_steps = sum(e['episode_length'] for e in episodes)
    interventions = sum(e['rta_interventions'] for e in episodes)
    report = dict(baseline_report=str(baseline_path), baseline_report_sha256=baseline_hash,
                  checkpoint=str(checkpoint), checkpoint_sha256=model_hash, data_dir=str(data),
                  selection_manifest=str(manifest_path), input_file_sha256=hashes,
                  cohort_type=manifest.get('cohort_type', 'unfiltered_validation'),
                  eligible_as_unfiltered_validation=baseline.get('eligible_as_unfiltered_validation', False),
                  environment_config=config, device='cpu', deterministic=True, rta_enabled=True,
                  runtime_assurance=rta_config, rta_config_file=str(config_path), rta_config_sha256=config_hash,
                  source_file_sha256={str(p.relative_to(ROOT)): sha for p, sha in source_hashes.items()},
                  intervention_steps=interventions, intervention_rate_step_weighted=interventions / total_steps,
                  summary=summary, comparison=comparison, episodes=episodes)
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'results.json').open('x', encoding='utf-8') as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write('\n')
    print(json.dumps(comparison, indent=2, allow_nan=False))
    print(f'Saved {output / "results.json"}')


if __name__ == '__main__':
    main()
