"""Evaluate both arms of the full Waymo Adv-BMT rear-attack companion cohort."""

import argparse
import json
import math
from pathlib import Path

from audit_waymo_rear_collisions import ContactAudit
from summarize_native_dynamic_subset import digest, summarize


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write('\n')


class AttackerAudit(ContactAudit):
    def __init__(self, env, entries):
        super().__init__(env, [e['scenario_id'] for e in entries])
        self.entries = entries

    def _sample_attacker_presence(self, step):
        manager = self.env.engine.traffic_manager
        if self.audit['attacker_id'] in manager.scenario_id_to_obj_id:
            self.audit['attacker_present_steps'].append(step)

    def reset(self, *, seed):
        result = super().reset(seed=seed)
        entry = self.entries[seed]
        metadata = self.env.engine.data_manager.current_scenario['metadata']
        if (str(metadata['new_adv_id']) != entry['attacker_id']
                or metadata['rear_attack']['anchor_step'] != entry['anchor_step']):
            raise RuntimeError(f'Attacker does not match the manifest in {entry["scenario_id"]}')
        self.audit.update(attacker_id=entry['attacker_id'], anchor_step=entry['anchor_step'], attacker_present_steps=[])
        self._sample_attacker_presence(0)
        return result

    def step(self, action):
        result = super().step(action)
        self._sample_attacker_presence(self.control_step)
        return result


def run(args):
    from metadrive.scenario.utils import read_dataset_summary
    import torch
    from eval_td3_policy import build_eval_env, load_td3_model
    from eval_td3_policy_rta import build_rta_plugin, evaluate

    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    data, baseline_path = (p.resolve(strict=True) for p in (args.attack_dir, args.native_baseline))
    manifest_path = data / 'selection_manifest.json'
    manifest, reference = read(manifest_path), read(baseline_path)
    ref_hash = digest(baseline_path)
    config_path = args.rta_config.resolve(strict=True) if args.rta_config else None
    config_hash = digest(config_path) if config_path else None
    if (args.mode == 'none') != (config_path is None):
        raise ValueError('Only the RTA arm requires an explicit config')
    entries = manifest['scenarios']
    ids = [e['scenario_id'] for e in entries]
    ref_ids = [e['scenario_id'] for e in reference['episodes']]
    if (manifest['cohort_type'] != 'paired_native_waymo_advbmt_rear_3s'
            or manifest['settings']['selected_using_td3_or_rta_outcomes']
            or reference['rta_enabled'] or len(ids) != 100 or len(set(ids)) != 100 or ids != ref_ids
            or manifest['settings']['source_report_sha256'] != ref_hash
            or [e['source_index'] for e in entries] != list(range(100))):
        raise ValueError('Attack variants must be the full ordered companion of the frozen native cohort')

    checkpoint = Path(reference['checkpoint']).resolve(strict=True)
    file_hashes = {e['file']: e['file_sha256'] for e in entries}
    file_hashes.update({name: digest(data / name) for name in
                        ('selection_manifest.json', 'dataset_summary.pkl', 'dataset_mapping.pkl')})
    _, files, mapping = read_dataset_summary(data)
    if files != [e['file'] for e in entries] or any(mapping.values()):
        raise ValueError('Attack dataset index mismatch')

    def check_inputs():
        if (digest(checkpoint) != reference['checkpoint_sha256'] or digest(baseline_path) != ref_hash
                or (config_path is not None and digest(config_path) != config_hash)
                or any(digest(data / name) != sha for name, sha in file_hashes.items())):
            raise ValueError('An evaluation input changed')

    check_inputs()
    torch.set_num_threads(1)
    model = load_td3_model(checkpoint, 'cpu')
    plugin = build_rta_plugin(args.mode, str(config_path) if config_path else None)
    cfg = reference['environment_config']
    env, count = build_eval_env(data, horizon=cfg['horizon'], crash_vehicle_done=cfg['crash_vehicle_done'])
    audited = AttackerAudit(env, entries)
    try:
        actual_cfg = json.loads(json.dumps(env.config.get_dict(), default=repr))
        if count != len(entries) or any(actual_cfg.get(k) != cfg.get(k)
                                       for k in actual_cfg.keys() | cfg.keys() if k != 'data_directory'):
            raise ValueError('Settings differ from the fixed native evaluation')
        print(f'Evaluating the full Adv-BMT attack cohort with {args.mode}', flush=True)
        summary, episodes = evaluate(model, audited, count, 0, count, True, plugin)
    finally:
        audited.close()
    if audited.resets != ids or len(audited.audits) != 100 or len(episodes) != 100:
        raise RuntimeError('Missing or out-of-order attack evaluations')
    check_inputs()

    for entry, trace, episode in zip(entries, audited.audits, episodes):
        if trace['scenario_index'] != episode['scenario_index'] or not math.isclose(
                episode['reference_route_length'], entry['reference_route_length_m'], rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError('Pair index or reference route mismatch')
        contacts = [c for c in trace['physical_contacts'] if c['vehicle_id'] == trace['attacker_id']]
        rear = [c for c in contacts if c['strict_rear']]
        present = trace['attacker_present_steps']
        episode.update(scenario_id=trace['scenario_id'], attacker_seen=bool(present or contacts),
                       attacker_seen_at_reset=0 in present, attacker_contact=bool(contacts),
                       attacker_rear_collision=bool(rear),
                       any_vehicle_rear_collision=any(c['strict_rear'] for c in trace['physical_contacts']),
                       reached_anchor_step=episode['episode_length'] >= trace['anchor_step'],
                       attacker_seen_at_anchor_step=trace['anchor_step'] in present,
                       first_attacker_contact=contacts[0] if contacts else None,
                       first_attacker_rear_contact=rear[0] if rear else None, contact_audit=trace)
    report = dict(dataset=str(data), dataset_manifest=str(manifest_path), input_hashes=file_hashes,
                  native_reference=str(baseline_path), native_reference_sha256=ref_hash,
                  checkpoint_sha256=reference['checkpoint_sha256'], environment_config=actual_cfg,
                  genuine_accident_definition='Any confirmed ego rear contact; vehicle behind, aligned within 45 degrees, contact on ego tail',
                  rta_enabled=plugin is not None, runtime_assurance=plugin.describe() if plugin else {'name': 'none'},
                  rta_config_file=str(config_path) if config_path else None, rta_config_sha256=config_hash,
                  summary=summary, arm=arm_statistics(episodes), episodes=episodes)
    save(output, report)
    print(json.dumps(report['arm']), flush=True)
    print(f'Saved {output}', flush=True)


ATTACK_EVENTS = ('attacker_seen', 'attacker_seen_at_reset', 'reached_anchor_step', 'attacker_seen_at_anchor_step',
                 'attacker_contact', 'attacker_rear_collision', 'any_vehicle_rear_collision')


def arm_statistics(episodes):
    if not episodes:
        return None
    counts = {key: sum(e[key] for e in episodes) for key in ATTACK_EVENTS}
    return dict(**summarize(episodes), attack_counts=counts,
                attack_rates={key: count / len(episodes) for key, count in counts.items()},
                unlocalized_vehicle_flag_scenarios=[e['scenario_index'] for e in episodes
                    if e['contact_audit']['native_vehicle_steps_without_contact']])


def compare(args):
    old, new = read(args.off), read(args.on)
    before, after = old['episodes'], new['episodes']
    if (old['rta_enabled'] or not new['rta_enabled'] or len(before) != 100 or len(after) != 100
            or [e['scenario_id'] for e in before] != [e['scenario_id'] for e in after]
            or any(old[k] != new[k] for k in ('dataset', 'input_hashes', 'native_reference_sha256',
                                               'checkpoint_sha256', 'environment_config'))):
        raise ValueError('Run reports are not a strict pair')
    paired = list(zip(before, after))
    common_seen = [(a, b) for a, b in paired if a['attacker_seen'] and b['attacker_seen']]
    shared_at_reset = [(a, b) for a, b in paired if a['attacker_seen_at_reset'] and b['attacker_seen_at_reset']]
    result = dict(no_rta=str(args.off.resolve()), rta=str(args.on.resolve()), no_rta_sha256=digest(args.off),
                  rta_sha256=digest(args.on), dataset=old['dataset'], checkpoint_sha256=old['checkpoint_sha256'],
                  all_no_rta=old['arm'], all_rta=new['arm'],
                  both_arms_saw_attack=dict(count=len(common_seen),
                      no_rta=arm_statistics([a for a, b in common_seen]), rta=arm_statistics([b for a, b in common_seen])),
                  both_arms_attacker_at_reset=dict(count=len(shared_at_reset),
                      no_rta=arm_statistics([a for a, b in shared_at_reset]), rta=arm_statistics([b for a, b in shared_at_reset])),
                  transitions={key: dict(no_rta_only=[a['scenario_index'] for a, b in paired if a[key] and not b[key]],
                                         rta_only=[a['scenario_index'] for a, b in paired if b[key] and not a[key]],
                                         both=[a['scenario_index'] for a, b in paired if a[key] and b[key]])
                               for key in (*ATTACK_EVENTS, 'collision', 'out_of_road', 'arrive_dest')})
    save(args.output, result)
    print(f'Saved {args.output.resolve()}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    evaluate_parser = commands.add_parser('run')
    for name in ('attack-dir', 'native-baseline', 'output'):
        evaluate_parser.add_argument(f'--{name}', type=Path, required=True)
    evaluate_parser.add_argument('--mode', choices=['none', 'fsm_hocbf_qp'], required=True)
    evaluate_parser.add_argument('--rta-config', type=Path)
    evaluate_parser.set_defaults(action=run)
    pair_parser = commands.add_parser('compare')
    for name in ('off', 'on', 'output'):
        pair_parser.add_argument(f'--{name}', type=Path, required=True)
    pair_parser.set_defaults(action=compare)
    args = parser.parse_args()
    args.action(args)


if __name__ == '__main__':
    main()
