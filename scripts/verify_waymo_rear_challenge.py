"""Independently verify screened rear-end variants in file-backed MetaDrive, with RTA off."""

import argparse
from collections import Counter
import json
from pathlib import Path
import pickle
import shutil

from audit_waymo_rear_collisions import ContactAudit
from summarize_native_dynamic_subset import digest


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, contents):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(contents, stream, indent=2, allow_nan=False)
        stream.write('\n')


def add_index(directory, entries, scenarios):
    from metadrive.scenario import ScenarioDescription as SD
    from metadrive.scenario.utils import read_dataset_summary
    from scenarionet.common_utils import save_summary_and_mapping

    names = [entry['filename'] for entry in entries]
    indexed = [(directory / name).exists() for name in (SD.DATASET.SUMMARY_FILE, SD.DATASET.MAPPING_FILE)]
    if any(indexed):
        if not all(indexed):
            raise ValueError(f'Incomplete index in {directory}')
        _, current, paths = read_dataset_summary(directory)
        if current != names or paths != dict.fromkeys(names, ''):
            raise ValueError(f'Existing index does not match the screened scenarios in {directory}')
        return
    save_summary_and_mapping(directory / SD.DATASET.SUMMARY_FILE, directory / SD.DATASET.MAPPING_FILE,
                             {name: scenarios[name]['metadata'] for name in names}, dict.fromkeys(names, ''))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mining-manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists() or args.output_dir.exists():
        raise FileExistsError('Verification requires new destinations')
    mining = read_json(args.mining_manifest)
    arguments = mining['arguments']
    if (len(mining['sources']) != 100 or {row['source_index'] for row in mining['sources']} != set(range(100))
            or not arguments.get('frozen_baseline')):
        raise ValueError('Generation has not finished the fixed 100-case scan')
    source_report = Path(arguments['frozen_baseline'])
    if digest(source_report) != mining['frozen_baseline_sha256']:
        raise ValueError('The frozen evaluation report differs from the generation manifest')
    baseline = read_json(source_report)
    source_manifest = read_json(Path(baseline['selection_manifest']))
    checkpoint = Path(baseline['checkpoint'])
    if digest(checkpoint) != baseline['checkpoint_sha256'] or baseline['rta_enabled']:
        raise ValueError('Expected the same frozen no-RTA TD3')
    screened = Path(arguments['selected_dir']).resolve(strict=True)
    source_dir = Path(arguments['source_dir']).resolve(strict=True)
    ordered = sorted(mining['selected'], key=lambda row: row['source_index'])
    scenarios, attacker_ids, ids = {}, {}, []
    for item in ordered:
        filename, source_index = item['filename'], item['source_index']
        with (screened / filename).open('rb') as stream:
            candidate = pickle.load(stream)
        source_entry = source_manifest['scenarios'][source_index]
        source_path = source_dir / source_entry['file']
        if digest(source_path) != baseline['input_file_sha256'][source_entry['file']]:
            raise ValueError(f'Original scenario was modified: {source_path}')
        with source_path.open('rb') as stream:
            source = pickle.load(stream)
        actor = candidate['metadata']['new_adv_id']
        if (candidate['id'] != source['id'] or source['id'] != item['scenario_id']
                or candidate['length'] != source['length'] or actor in source['tracks']
                or set(candidate['tracks']) != set(source['tracks']) | {actor}
                or pickle.dumps(candidate['map_features']) != pickle.dumps(source['map_features'])
                or pickle.dumps(candidate.get('dynamic_map_states')) != pickle.dumps(source.get('dynamic_map_states'))
                or any(pickle.dumps(candidate['tracks'][key]) != pickle.dumps(track)
                       for key, track in source['tracks'].items())):
            raise ValueError(f'Variant does not preserve the original route, map and traffic: {filename}')
        scenarios[filename] = candidate
        attacker_ids[filename] = actor
        ids.append(candidate['id'])
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('No unique screened candidates to verify')

    add_index(screened, ordered, scenarios)
    import torch
    from eval_td3_policy import build_eval_env, load_td3_model
    from eval_td3_policy_rta import evaluate

    torch.set_num_threads(1)
    model = load_td3_model(checkpoint, 'cpu')
    cfg = baseline['environment_config']
    env, count = build_eval_env(screened, horizon=cfg['horizon'], crash_vehicle_done=cfg['crash_vehicle_done'])
    audit = ContactAudit(env, ids)
    try:
        actual_cfg = json.loads(json.dumps(env.config.get_dict(), default=repr))
        if count != len(ids) or any(cfg.get(k) != actual_cfg.get(k)
                                    for k in cfg.keys() | actual_cfg.keys() if k not in ('data_directory', 'num_scenarios')):
            raise ValueError('File-backed verification does not match the baseline protocol')
        summary, episodes = evaluate(model, audit, count, 0, count, True, None)
    finally:
        audit.close()
    if audit.resets != ids or len(audit.audits) != count or len(episodes) != count:
        raise RuntimeError('Incomplete contact verification')

    accepted, verified = [], []
    for item, episode, trace in zip(ordered, episodes, audit.audits):
        actor_id = attacker_ids[item['filename']]
        contacts = [c for c in trace['physical_contacts'] if c['vehicle_id'] == actor_id]
        strict = [c for c in contacts if c['strict_rear']]
        keep = bool(strict and contacts[0]['step'] >= 10)
        row = dict(item, independently_confirmed=keep, attacker_id=actor_id,
                   first_attacker_contact_step=contacts[0]['step'] if contacts else None,
                   first_confirmed_rear_contact=strict[0] if strict else None,
                   candidate_sha256=digest(screened / item['filename']))
        verified.append(dict(row, episode=episode, contact_audit=trace))
        if keep:
            accepted.append(dict(row, scenario_index=len(accepted)))

    stats = dict(source_scenarios=len(mining['sources']), generated_candidates=len(mining['attempts']),
                 attempts_by_outcome=dict(Counter(a['status'] for a in mining['attempts'])),
                 source_statuses=dict(Counter(s['status'] for s in mining['sources'])),
                 screened_scenarios=len(ordered), confirmed_scenarios=len(accepted),
                 rejected_on_independent_replay=len(ordered)-len(accepted))
    result_manifest = dict(cohort_type='baseline_collision_conditioned_rear_challenge',
                           source_manifest=baseline['selection_manifest'],
                           source_manifest_sha256=digest(Path(baseline['selection_manifest'])),
                           mining_manifest=str(args.mining_manifest.resolve()),
                           mining_manifest_sha256=digest(args.mining_manifest),
                           verification_report=str(args.report.resolve()), rta_used_for_selection=False,
                           checkpoint_sha256=baseline['checkpoint_sha256'],
                           crash_vehicle_done=cfg['crash_vehicle_done'], counts=stats,
                           scenarios=accepted)
    if accepted:
        stage = args.output_dir.with_name(args.output_dir.name + '.staging')
        stage.mkdir()
        for item in accepted:
            shutil.copyfile(screened / item['filename'], stage / item['filename'])
            if digest(stage / item['filename']) != item['candidate_sha256']:
                raise RuntimeError('Exported scenario differs from its independently verified copy')
        add_index(stage, accepted, scenarios)
        write_json(stage / 'selection_manifest.json', result_manifest)
        stage.rename(args.output_dir)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.report, dict(result_manifest, prefiltered_replay_summary=summary, verification=verified))
    print(json.dumps(stats), flush=True)


if __name__ == '__main__':
    main()
