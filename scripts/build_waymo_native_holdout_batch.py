"""Freeze a random batch after policy-independent route and simulator checks."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import pickle
import random
import shutil
import sys
import tempfile

from convert_waymo_validation_subset import FRAME_CRC, index_shard, masked_crc32c, read_record

ROOT = Path(__file__).resolve().parents[1]
MIN_ROUTE_M = 2.0
CHECK_CHUNK = 20
SCENE_ERRORS = (AssertionError, IndexError, KeyError, TypeError, ValueError)


def verify(folder, entries):
    import numpy as np
    from eval_td3_policy import build_eval_env

    results = []
    env = None
    try:
        for i, row in enumerate(entries):
            if env is None:
                env, count = build_eval_env(folder, horizon=100, crash_vehicle_done=False)
                if count != len(entries):
                    raise RuntimeError(f"Unexpected index size: {count} (expected {len(entries)})")
            try:
                observation, _ = env.reset(seed=i)
                sid = env.engine.data_manager.current_scenario_id
                if sid != row["scenario_id"]:
                    raise RuntimeError(f"Index {i}: expected {row['scenario_id']}, read {sid}")
                length = float(env.agent.navigation.reference_trajectory.length)
                if not math.isfinite(length) or length < MIN_ROUTE_M:
                    results.append(dict(reason="short_or_invalid_loaded_route"))
                elif not np.isfinite(observation).all():
                    results.append(dict(reason="nonfinite_reset_observation"))
                else:
                    nxt, _, _, _, info = env.step(np.zeros(2, dtype=np.float32))
                    if not np.isfinite(nxt).all():
                        results.append(dict(reason="nonfinite_first_step_observation"))
                    elif info.get("arrive_dest", False):
                        results.append(dict(reason="already_at_destination_after_neutral_step"))
                    else:
                        results.append(dict(reference_route_length_m=length))
            except SCENE_ERRORS as exc:
                results.append(dict(reason="scene_reset_or_step_error", detail=repr(exc)))
                env.close()
                env = None
    finally:
        if env is not None:
            env.close()
    return results


def build(base, shards, output, count, seed):
    from metadrive.scenario import ScenarioDescription as SD
    from metadrive.scenario.parse_object_state import get_idm_route, parse_full_trajectory
    from metadrive.scenario.utils import read_dataset_summary, read_scenario_data
    from scenarionet.common_utils import save_summary_and_mapping
    from scenarionet.converter.waymo.utils import SPLIT_KEY, convert_waymo_scenario
    from scenarionet.converter.waymo.waymo_protos.scenario_pb2 import Scenario

    stage = output.with_name(output.name + ".staging")
    if output.parent != base or output.exists() or stage.exists():
        raise ValueError("Expected a new output and staging directory under Baseline Scenarios")
    if count <= 0 or not shards or len(shards) != len(set(shards)):
        raise ValueError("Expected a positive count and distinct raw shards")
    stage.mkdir()

    training = base / "scenarionet_waymo_training_500"
    training_summary, _, _ = read_dataset_summary(training)
    training_ids = {str(row["scenario_id"]) for row in training_summary.values()}
    if len(training_ids) != 500:
        raise RuntimeError("Expected 500 distinct TD3 training scenarios")
    prior_ids, input_manifests = set(), {}
    paths = list(base.glob("scenarionet_waymo*/selection_manifest.json"))
    paths += list((ROOT / "analysis_outputs").glob("waymo_native_rear_failure_discovery_*/shard_*/candidate_manifest.json"))
    for path in sorted(paths):
        source = path.read_bytes()
        input_manifests[str(path)] = sha256(source).hexdigest()
        prior_ids.update(str(row["scenario_id"]) for row in json.loads(source)["scenarios"])

    eligible, sources = {}, []
    seen = set()
    for shard in sorted(shards):
        index, checksum = index_shard(shard, Scenario)
        overlap = seen.intersection(index)
        seen.update(index)
        for sid, (ordinal, offset) in index.items():
            if sid not in training_ids and sid not in prior_ids and sid not in overlap:
                eligible[sid] = shard, ordinal, offset
        sources.append(dict(file=shard.name, sha256=checksum, records=len(index),
                            duplicates_in_earlier_shards=len(overlap)))
        print(f"Indexed {shard.name}: {len(index)} raw records", flush=True)
    order = sorted(eligible)
    random.Random(seed).shuffle(order)
    order_digest = sha256("\n".join(order).encode()).hexdigest()
    accepted, rejected, summaries = [], [], {}
    cursor = 0
    sys.path.insert(0, str(ROOT))

    def write_index(folder, summary):
        save_summary_and_mapping(
            folder / SD.DATASET.SUMMARY_FILE, folder / SD.DATASET.MAPPING_FILE,
            summary, {name: "" for name in summary},
        )

    def export_candidate(sid, folder):
        shard, ordinal, offset = eligible[sid]
        row = dict(scenario_id=sid, source_shard=shard.name, source_record_index=ordinal)
        with shard.open("rb") as stream:
            stream.seek(offset)
            _, payload, trailer = read_record(stream, shard.stat().st_size)
        raw = Scenario.FromString(payload)
        if raw.scenario_id != sid or FRAME_CRC.unpack(trailer)[0] != masked_crc32c(payload):
            raise RuntimeError(f"TFRecord integrity check failed: {sid}")
        try:
            raw.scenario_id = sid + SPLIT_KEY + shard.name
            scene = convert_waymo_scenario(raw, version="v1.2")
            if scene[SD.ID] != sid:
                raise RuntimeError(f"ScenarioNet changed the original ID: {sid}")
            route_m = float(get_idm_route(parse_full_trajectory(scene.get_sdc_track())).length)
            if not math.isfinite(route_m) or route_m < MIN_ROUTE_M:
                return row, None, dict(reason="reference_route_below_2m_or_invalid",
                                       route_m=route_m if math.isfinite(route_m) else None)
            SD.update_summaries(scene)
            data = scene.to_dict()
            SD.sanity_check(data, check_self_type=True)
        except SCENE_ERRORS as exc:
            return row, None, dict(reason="invalid_conversion_or_route", detail=repr(exc))
        name = SD.get_export_file_name("waymo", "v1.2", sid)
        with (folder / name).open("xb") as stream:
            pickle.dump(data, stream)
        return dict(row, file=name, frames=scene[SD.LENGTH]), scene[SD.METADATA], None

    while len(accepted) < count and cursor < len(order):
        # Everything inside this temporary directory was created for this check.
        with tempfile.TemporaryDirectory(prefix="verify-", dir=stage) as temp:
            folder = Path(temp).resolve()
            if folder.parent != stage.resolve():
                raise RuntimeError("Unexpected verification directory")
            chunk, meta = [], {}
            quota = min(CHECK_CHUNK, count - len(accepted))
            while len(chunk) < quota and cursor < len(order):
                cursor += 1
                row, summary, failure = export_candidate(order[cursor - 1], folder)
                row["candidate_rank"] = cursor
                if failure:
                    rejected.append(dict(row, **failure))
                else:
                    chunk.append(row)
                    meta[row["file"]] = summary
            if not chunk:
                break
            write_index(folder, meta)
            for row, check in zip(chunk, verify(folder, chunk)):
                if "reason" in check:
                    rejected.append(dict(row, **check))
                else:
                    name = row["file"]
                    shutil.copyfile(folder / name, stage / name)
                    summaries[name] = meta[name]
                    accepted.append(dict(row, scenario_index=len(accepted), **check))
            print(f"Eligible scenes: {len(accepted)}/{count}; screened {cursor}, excluded {len(rejected)}",
                  flush=True)
    if len(accepted) != count or cursor != len(accepted) + len(rejected):
        raise RuntimeError(f"Insufficient eligible scenes or inconsistent counts: {len(accepted)}, {cursor}")
    write_index(stage, summaries)
    _, names, mapping = read_dataset_summary(stage)
    ids = [row["scenario_id"] for row in accepted]
    if (len(set(ids)) != count or set(ids) & (training_ids | prior_ids)
            or [read_scenario_data(stage / mapping[name] / name)[SD.ID] for name in names] != ids):
        raise RuntimeError("Final ScenarioNet index, order or exclusions did not verify")
    for row, check in zip(accepted, verify(stage, accepted)):
        if "reason" in check or not math.isclose(
            row["reference_route_length_m"], check["reference_route_length_m"], abs_tol=1e-6,
        ):
            raise RuntimeError(f"Scene changed under final index: {row['scenario_id']}, {check}")
    manifest = dict(
        cohort_type="native_route_eligible_holdout",
        source=dict(dataset="Waymo Open Motion Dataset", version="v1.2", split="validation", shards=sources),
        training_scenarios_checked=len(training_ids), selected_overlap_with_training=0,
        excluded_validation_manifests=input_manifests, selected_overlap_with_excluded_validation=0,
        sampling=dict(count=count, seed=seed, pool_size=len(order), candidate_order_sha256=order_digest,
                      rule="Sort unique IDs after exclusions, shuffle with seed, keep first eligible scenes.",
                      uses_route_length_or_model_results=True, uses_route_length=True,
                      uses_model_results=False, trajectory_edits=False, min_reference_route_m=MIN_ROUTE_M,
                      excludes_neutral_first_step_arrival=True),
        verification=dict(candidates_screened=cursor, scenarionet_readbacks_passed=count,
                          metadrive_resets_passed=count, metadrive_zero_action_steps_passed=count,
                          short_reference_routes_below_2_m=0,
                          excluded_by_reason=dict(Counter(row["reason"] for row in rejected))),
        rejected_candidates=sorted(rejected, key=lambda row: row["candidate_rank"]), scenarios=accepted,
    )
    with (stage / "selection_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
    stage.rename(output)
    print(json.dumps(dict(output=str(output), **manifest["verification"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--shard", required=True, type=Path, action="append")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    build(args.base.resolve(strict=True), [p.resolve(strict=True) for p in args.shard],
          args.output.resolve(), args.count, args.seed)
