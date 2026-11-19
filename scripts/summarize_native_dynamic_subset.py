"""Freeze the 71-case native subset and reaggregate existing, unmodified rollouts."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return Path(path).read_text(encoding='utf-8')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(episodes):
    if not episodes:
        raise ValueError('Cannot summarize an empty subset')
    count = len(episodes)
    mean = lambda field: sum(e[field] for e in episodes) / count
    total_steps = sum(e['episode_length'] for e in episodes)
    collisions = sum(bool(e['collision']) for e in episodes)
    final_collisions = sum(bool(e['crash']) for e in episodes)
    roads = sum(bool(e['out_of_road']) for e in episodes)
    arrivals = sum(bool(e['arrive_dest']) for e in episodes)
    clean = sum(bool(e['arrive_dest'] and not e['collision'] and not e['out_of_road']) for e in episodes)
    return dict(count=count, reward=mean('reward'), completion=mean('route_completion'),
        collisions=collisions, collision_rate=collisions / count,
        final_frame_collisions=final_collisions, final_frame_collision_rate=final_collisions / count,
        road_events=roads, road_event_rate=roads / count,
        arrivals=arrivals, arrival_rate=arrivals / count,
        clean_arrivals=clean, clean_arrival_rate=clean / count,
        average_episode_steps=total_steps / count,
        average_speed_mps=sum(e['avg_speed_mps'] * e['episode_length'] for e in episodes) / total_steps,
        termination_counts=dict(Counter(e['termination_reason'] for e in episodes)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    dataset_audit = ROOT / 'analysis_outputs/native_td3_diagnosis_20261118/dataset.json'
    records = json.loads(read(dataset_audit))['records'][:100]
    retained = [r for r in records if r['route_length'] >= 2.]
    excluded = [r for r in records if r['route_length'] < 2.]
    assert len(retained) == 71 and len(excluded) == 29
    retained_indices = {r['index'] for r in retained}
    data = ROOT / 'Baseline Scenarios/scenarionet_waymo_training_500'
    assert all(digest(data / r['filename']) == r['sha256'] for r in records)
    manifest = dict(filter='reference_trajectory.length >= 2 metres',
        selection_uses_model_outcomes=False, original_scenarios=100,
        retained_scenarios=71, excluded_scenarios=29,
        retained=retained, excluded=excluded, dataset_audit_sha256=digest(dataset_audit),
        note='In-sample native subset. Reaggregation only, not a new rollout or an independent validation set. No scenario files deleted.')
    (output / 'scenario_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    results = {}
    for name, terminate in [('upstream_public_protocol', False), ('collision_stop_protocol', True)]:
        source = ROOT / f'analysis_outputs/td3_collision_protocol_20261116/native100_terminate_{str(terminate).lower()}.json'
        report = json.loads(read(source))
        assert report['rta_enabled'] is False
        assert report['crash_vehicle_done'] is terminate
        assert report['environment_config']['relax_out_of_road_done'] is False
        assert report['reproducibility']['scenario_hashes_unchanged']
        assert digest(report['checkpoint']) == report['reproducibility']['checkpoint_sha256']
        episodes = report['episodes']
        assert [e['scenario_index'] for e in episodes] == list(range(100))
        assert all(math.isclose(e['reference_route_length'], records[e['scenario_index']]['route_length'],
                                rel_tol=1e-6, abs_tol=1e-8) for e in episodes)
        kept = [e for e in episodes if e['scenario_index'] in retained_indices]
        results[name] = dict(source=str(source), source_sha256=digest(source),
            checkpoint_sha256=report['reproducibility']['checkpoint_sha256'],
            before_100=summarize(episodes), after_71=summarize(kept),
            excluded_29=summarize([e for e in episodes if e['scenario_index'] not in retained_indices]))
        assert math.isclose(results[name]['before_100']['reward'], report['summary']['reward'], abs_tol=1e-9)
        assert math.isclose(results[name]['before_100']['completion'], report['summary']['completion'], abs_tol=1e-9)
        print(name, json.dumps(results[name]['after_71']), flush=True)
    result = dict(rta_enabled=False, selection=manifest['filter'], reaggregation_only=True,
        original_actors_preserved=True, no_visualization_only_rollouts_used=True,
        note='Collision/road/arrival events can overlap. Speed uses the original control-step-weighted mean.',
        results=results)
    (output / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
