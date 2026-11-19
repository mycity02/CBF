"""Generate the unfiltered Adv-BMT companion of the frozen 100-case validation set."""

import argparse
from collections import Counter
import copy
import json
import math
from pathlib import Path
import pickle
import random
import sys

from summarize_native_dynamic_subset import ROOT, digest


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def geometry(scenario, actor_id, step):
    ego_id = scenario['metadata']['sdc_id']
    ego, actor = [scenario['tracks'][i]['state'] for i in (ego_id, actor_id)]
    if not (ego['valid'][step] and actor['valid'][step]):
        return None
    dx, dy = actor['position'][step, :2] - ego['position'][step, :2]
    yaw = float(ego['heading'][step])
    c, s = math.cos(yaw), math.sin(yaw)
    delta = float(actor['heading'][step] - ego['heading'][step])
    return dict(longitudinal_m=float(dx*c + dy*s), lateral_m=float(dy*c - dx*s),
                heading_difference_deg=math.degrees(math.atan2(math.sin(delta), math.cos(delta))))


def verify_filebacked(dataset, cases, baseline):
    import numpy as np
    from eval_td3_policy import build_eval_env

    config = baseline['environment_config']
    env, count = build_eval_env(dataset, horizon=config['horizon'], start_index=0,
                                crash_vehicle_done=config['crash_vehicle_done'])
    try:
        actual = json.loads(json.dumps(env.config.get_dict(), default=repr))
        if count != len(cases) or any(actual.get(k) != config.get(k) for k in actual.keys() | config.keys()
                                      if k not in {'data_directory', 'num_scenarios'}):
            raise ValueError('Attack dataset cannot be loaded with the frozen evaluation settings')
        for index, case in enumerate(cases):
            obs, _ = env.reset(seed=index)
            if env.engine.data_manager.current_scenario_id != case['scenario_id'] or not np.isfinite(obs).all():
                raise ValueError(f'File-backed reset failed for scene {case["scenario_id"]}')
            reference_length = float(env.agent.navigation.reference_trajectory.length)
            if not math.isclose(reference_length, case['reference_route_length_m'], rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError(f'Original reference path was changed for scene {case["scenario_id"]}')
            manager = env.engine.traffic_manager
            start = case['attacker_id'] in manager.scenario_id_to_obj_id
            obs, _, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
            if not np.isfinite(obs).all():
                raise ValueError(f'Non-finite first-step state for scene {case["scenario_id"]}')
            case['verification'] = dict(attacker_loaded_at_reset=start,
                attacker_present_after_first_step=case['attacker_id'] in manager.scenario_id_to_obj_id,
                first_step_native_vehicle_contact_flag=bool(info.get('crash_vehicle', False)),
                first_step_done=bool(terminated or truncated))
            if (index + 1) % 10 == 0:
                print(f'File-backed resets and first steps verified: {index+1}/{count}', flush=True)
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--bmt-checkpoint', type=Path, default=ROOT/'bmt/ckpt/last.ckpt')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    baseline_path, checkpoint = (x.resolve(strict=True) for x in (a.baseline, a.bmt_checkpoint))
    output = a.output.resolve()
    stage = output.with_name(output.name + '.staging')
    if output.exists() or stage.exists() != a.resume:
        raise FileExistsError('Use a new destination, or --resume with only an existing staging directory')
    baseline = load_json(baseline_path)
    source_manifest_path = Path(baseline['selection_manifest'])
    source = source_manifest_path.parent
    entries = load_json(source_manifest_path)['scenarios']
    order = [entry['scenario_id'] for entry in entries]
    if (baseline['rta_enabled'] or len(set(order)) != 100 or len(order) != 100
            or order != [e['scenario_id'] for e in baseline['episodes']]
            or source.resolve() != Path(baseline['data_dir']).resolve()):
        raise ValueError('Expected the frozen ordered native 100-case evaluation')

    def verify_source():
        for name, sha in baseline['input_file_sha256'].items():
            if digest(source / name) != sha:
                raise RuntimeError(f'Original frozen dataset changed: {name}')

    verify_source()
    settings = dict(source_report=str(baseline_path), source_report_sha256=digest(baseline_path),
                    source_manifest=str(source_manifest_path), source_manifest_sha256=digest(source_manifest_path),
                    generator='Adv-BMT RearAttackSCGEN_Generator', bmt_checkpoint=str(checkpoint),
                    bmt_checkpoint_sha256=digest(checkpoint), generation_reference='recorded_waymo_sdc',
                    anchor_time_seconds=3.0, seed=a.seed, branch_count=1,
                    selected_using_td3_or_rta_outcomes=False)
    progress_path = stage / 'generation_progress.json'
    if a.resume:
        progress = load_json(progress_path)
        if progress['settings'] != settings:
            raise ValueError('Generation inputs changed after the run started')
    else:
        stage.mkdir()
        progress = dict(settings=settings, records=[])
        save_json(progress_path, progress)
    records = progress['records']
    for i, row in enumerate(records):
        if row['source_index'] != i or row['scenario_id'] != order[i]:
            raise ValueError('Cached outputs differ from the frozen source order')
        if row['file'] and digest(stage / row['file']) != row['file_sha256']:
            raise ValueError('Cached scenario was modified')

    sys.path.insert(0, str(ROOT))
    import numpy as np
    import torch
    from metadrive.scenario import ScenarioDescription as SD
    from metadrive.scenario.utils import read_dataset_summary, read_scenario_data
    from scenarionet.common_utils import save_summary_and_mapping
    from bmt.rl_train.train.scgen_rear_attack_generator import RearAttackSCGEN_Generator
    from mine_rear_collision_scenarios import preserve_source_tracks

    torch.set_num_threads(1)
    if len(records) < len(entries):
        generator = RearAttackSCGEN_Generator(ckpt_path=str(checkpoint), attack_time=3.0)
    for i in range(len(records), len(entries)):
        entry = entries[i]
        data = read_scenario_data(source / entry['file'])
        if data['id'] != order[i] or data['length'] != 91 or '99999' in data['tracks']:
            raise ValueError(f'Unexpected frame count or injected-track conflict: {order[i]}')
        centered = SD.centralize_to_ego_car_initial_position(copy.deepcopy(data))
        local_seed = a.seed + i
        random.seed(local_seed)
        np.random.seed(local_seed)
        torch.manual_seed(local_seed)
        torch.cuda.manual_seed_all(local_seed)
        generated = generator.generate_from_raw_SD(centered, track_length=data['length'])
        row = dict(scenario_id=data['id'], source_index=i, source_file=entry['file'], file=None, generation_seed=local_seed,
                   reference_route_length_m=baseline['episodes'][i]['reference_route_length'])
        if generated is None:
            row['status'] = 'no_generated_track'
        else:
            attack = preserve_source_tracks(data, centered, generated)
            actor = attack['metadata']['new_adv_id']
            anchor = attack['metadata']['rear_attack']['anchor_step']
            track = attack['tracks'][actor]['state']
            valid = np.asarray(track['valid'], dtype=bool)
            if anchor != 30 or not valid[anchor] or not np.isfinite(track['position'][valid]).all():
                raise ValueError(f'Generated track has an invalid anchor for source {data["id"]}')
            attack['metadata']['rear_attack'].update(source_index=i, generation_seed=local_seed)
            SD.sanity_check(attack)
            name = f'sd_{data["id"]}_advbmt_rear3s.pkl'
            with (stage / name).open('xb') as f:
                pickle.dump(attack, f)
            row.update(status='generated', file=name, file_sha256=digest(stage / name), attacker_id=actor,
                       valid_actor_at_reset=bool(valid[0]), anchor_step=anchor,
                       initial_geometry=geometry(attack, actor, 0), anchor_geometry=geometry(attack, actor, anchor))
        records.append(row)
        save_json(progress_path, progress)
        print(f'Generated source {i+1}/{len(entries)}: {row["status"]}', flush=True)

    cases = [r for r in records if r['status'] == 'generated']
    metadata, mapping = {}, {}
    for i, case in enumerate(cases):
        case['scenario_index'] = i
        filename = case['file']
        variant = read_scenario_data(stage / filename)
        base = read_scenario_data(source / case['source_file'])
        if (variant['id'] != base['id'] or set(variant['tracks']) != set(base['tracks']) | {case['attacker_id']}
                or any(pickle.dumps(variant[k]) != pickle.dumps(base[k]) for k in ('map_features', 'dynamic_map_states'))
                or any(pickle.dumps(variant['tracks'][key]) != pickle.dumps(track)
                       for key, track in base['tracks'].items())):
            raise RuntimeError(f'Background differs from source: {filename}')
        metadata[filename], mapping[filename] = variant['metadata'], ''
    summary_path, map_path = stage / SD.DATASET.SUMMARY_FILE, stage / SD.DATASET.MAPPING_FILE
    if not (summary_path.exists() or map_path.exists()):
        save_summary_and_mapping(summary_path, map_path, metadata, mapping)
    _, names, folder_mapping = read_dataset_summary(stage)
    if names != list(metadata) or folder_mapping != mapping:
        raise RuntimeError('Exported dataset index differs from the source order')
    if cases:
        verify_filebacked(stage, cases, baseline)
    verify_source()
    counters = dict(source_count=len(order), generated_count=len(cases), statuses=dict(Counter(r['status'] for r in records)),
                    short_reference_count=sum(r['reference_route_length_m'] < 2 for r in cases),
                    actor_valid_at_reset=sum(r['valid_actor_at_reset'] for r in cases),
                    meta_drive_actors_at_reset=sum(r['verification']['attacker_loaded_at_reset'] for r in cases),
                    initial_center_behind=sum(r['initial_geometry'] is not None and r['initial_geometry']['longitudinal_m'] < 0 for r in cases),
                    first_step_vehicle_contact_flags=sum(r['verification']['first_step_native_vehicle_contact_flag'] for r in cases))
    save_json(stage / 'selection_manifest.json', dict(cohort_type='paired_native_waymo_advbmt_rear_3s',
              settings=settings, counts=counters, all_source_records=records, scenarios=cases))
    stage.rename(output)
    print(json.dumps(dict(output=str(output), **counters)), flush=True)


if __name__ == '__main__':
    main()
