"""Export a fixed, disjoint Waymo validation sample without TensorFlow."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import pickle
import random
import re
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
FRAME_HEADER = struct.Struct("<QI")
FRAME_CRC = struct.Struct("<I")


def crc32c_table():
    table = []
    for byte in range(256):
        value = byte
        for _ in range(8):
            value = (value >> 1) ^ (0x82F63B78 if value & 1 else 0)
        table.append(value)
    return tuple(table)


CRC32C_TABLE = crc32c_table()


def masked_crc32c(data):
    crc = 0xFFFFFFFF
    for byte in data:
        crc = (crc >> 8) ^ CRC32C_TABLE[(crc ^ byte) & 0xFF]
    crc ^= 0xFFFFFFFF
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def read_record(stream, file_size):
    start = stream.tell()
    if start == file_size:
        return None
    header = stream.read(FRAME_HEADER.size)
    if len(header) != FRAME_HEADER.size:
        raise ValueError(f"Incomplete TFRecord header at offset {start}")
    size, header_crc = FRAME_HEADER.unpack(header)
    if header_crc != masked_crc32c(header[:8]):
        raise ValueError(f"Invalid TFRecord header CRC at offset {start}")
    if not 0 < size <= file_size - stream.tell() - FRAME_CRC.size:
        raise ValueError(f"Invalid TFRecord payload length at offset {start}")
    payload = stream.read(size)
    trailer = stream.read(FRAME_CRC.size)
    if len(payload) != size or len(trailer) != FRAME_CRC.size:
        raise ValueError(f"Truncated TFRecord at offset {start}")
    return header, payload, trailer


def index_shard(shard, scenario_type):
    by_id = {}
    digest = hashlib.sha256()
    with shard.open("rb") as stream:
        file_size = shard.stat().st_size
        ordinal = 0
        while True:
            offset = stream.tell()
            frame = read_record(stream, file_size)
            if frame is None:
                break
            _, payload, _ = frame
            for block in frame:
                digest.update(block)
            scenario = scenario_type.FromString(payload)
            scenario_id = scenario.scenario_id
            # Waymo uses hexadecimal IDs without zero-padding on every record.
            if not re.fullmatch(r"[0-9a-f]{1,16}", scenario_id):
                raise ValueError(f"Invalid Waymo scenario ID at record {ordinal}")
            if scenario_id in by_id:
                raise ValueError(f"Duplicate scenario ID inside validation shard at record {ordinal}")
            by_id[scenario_id] = (ordinal, offset)
            ordinal += 1
    return by_id, digest.hexdigest()


def select_scenarios(candidate_ids, excluded_ids, *, count, seed):
    eligible = sorted(set(candidate_ids) - set(excluded_ids))
    if not 0 < count <= len(eligible):
        raise ValueError("Requested sample size is not available after exclusions")
    return random.Random(seed).sample(eligible, count)


def verify_simulation(data_dir, selected, indices=None):
    # Use the same environment construction as the TD3 evaluation script.
    import numpy as np

    sys.path.insert(0, str(ROOT))
    from eval_td3_policy import build_eval_env

    env, count = build_eval_env(data_dir, horizon=100, crash_vehicle_done=False)
    try:
        if count != len(selected):
            raise RuntimeError(f"MetaDrive found {count} scenarios instead of {len(selected)}")
        checks = []
        for index in range(count) if indices is None else indices:
            scenario_id = selected[index]
            observation, _ = env.reset(seed=index)
            if env.engine.data_manager.current_scenario_id != scenario_id:
                raise RuntimeError(f"ScenarioNet ordering changed at index {index}")
            route_length = float(env.agent.navigation.reference_trajectory.length)
            if not math.isfinite(route_length) or not np.isfinite(observation).all():
                raise RuntimeError(f"Invalid initial navigation or observation at index {index}")
            next_observation, _, _, _, _ = env.step(np.zeros(2, dtype=np.float32))
            if not np.isfinite(next_observation).all():
                raise RuntimeError(f"Invalid first-step observation at index {index}")
            checks.append({"scenario_index": index, "scenario_id": scenario_id,
                           "reference_route_length_m": route_length})
            if len(checks) % 5 == 0:
                print(f"MetaDrive reset/step verified: {len(checks)}/{count if indices is None else len(indices)}",
                      flush=True)
        return checks
    finally:
        env.close()


def convert(shard, training_dir, output, *, count, seed, exclude_manifests=(), defer_sim_check=False):
    from metadrive.scenario import ScenarioDescription as SD
    from metadrive.scenario.utils import read_dataset_summary, read_scenario_data
    from scenarionet.common_utils import save_summary_and_mapping
    from scenarionet.converter.waymo.utils import SPLIT_KEY, convert_waymo_scenario
    from scenarionet.converter.waymo.waymo_protos.scenario_pb2 import Scenario

    stage = output.with_name(output.name + ".staging")
    if output == training_dir or output.exists() or stage.exists():
        raise FileExistsError("Destination or staging directory already exists; refusing to overwrite")
    if not output.parent.is_dir():
        raise FileNotFoundError("The output parent directory must already exist")

    training_summary, _, _ = read_dataset_summary(training_dir)
    training_ids = {str(meta["scenario_id"]) for meta in training_summary.values()}
    if len(training_ids) != len(training_summary):
        raise ValueError("Training scenario summary does not have unique IDs")
    indexed, shard_sha256 = index_shard(shard, Scenario)
    prior_validation_ids = set()
    exclusions = []
    for path in exclude_manifests:
        manifest_bytes = path.read_bytes()
        prior = json.loads(manifest_bytes)
        ids = {e["scenario_id"] for e in prior["scenarios"]}
        if len(ids) != len(prior["scenarios"]):
            raise ValueError(f"Duplicate IDs in exclusion list {path}")
        if prior["source"]["sha256"] == shard_sha256 and not ids <= indexed.keys():
            raise ValueError(f"The exclusion list includes IDs missing from its recorded shard: {path}")
        prior_validation_ids.update(ids)
        exclusions.append({"manifest": str(path), "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                           "scenarios": len(ids)})
    chosen = select_scenarios(indexed, training_ids | prior_validation_ids, count=count, seed=seed)
    overlap = set(indexed).intersection(training_ids)
    print(f"Indexed {len(indexed)} records; training overlap {len(overlap)}; "
          f"prior validation excluded {len(set(indexed) & prior_validation_ids)}; selected {len(chosen)}", flush=True)

    stage.mkdir()
    summary, mapping = {}, {}
    entries = []
    with shard.open("rb") as stream:
        file_size = shard.stat().st_size
        for scenario_id in chosen:
            ordinal, offset = indexed[scenario_id]
            stream.seek(offset)
            _, payload, trailer = read_record(stream, file_size)
            if FRAME_CRC.unpack(trailer)[0] != masked_crc32c(payload):
                raise ValueError(f"Invalid payload CRC in record {ordinal}")
            scenario = Scenario.FromString(payload)
            if scenario.scenario_id != scenario_id:
                raise ValueError("Source shard changed after indexing")
            scenario.scenario_id = scenario.scenario_id + SPLIT_KEY + shard.name
            converted = convert_waymo_scenario(scenario, version="v1.2")
            if converted[SD.ID] != scenario_id:
                raise RuntimeError("Converter did not preserve the original scenario ID")
            SD.update_summaries(converted)
            data = converted.to_dict()
            SD.sanity_check(data, check_self_type=True)
            filename = SD.get_export_file_name("waymo", "v1.2", scenario_id)
            with (stage / filename).open("xb") as destination:
                pickle.dump(data, destination)
            summary[filename] = converted[SD.METADATA]
            mapping[filename] = ""
            entries.append({"scenario_id": scenario_id, "source_record_index": ordinal,
                            "file": filename, "frames": converted[SD.LENGTH]})
            if len(entries) % 20 == 0:
                print(f"Converted and structure-checked: {len(entries)}/{count}", flush=True)
    save_summary_and_mapping(stage / SD.DATASET.SUMMARY_FILE,
                             stage / SD.DATASET.MAPPING_FILE, summary, mapping)
    loaded_summary, filenames, loaded_mapping = read_dataset_summary(stage)
    if list(loaded_summary) != [e["file"] for e in entries]:
        raise RuntimeError("Saved index order does not match the manifest")
    if [read_scenario_data(stage / loaded_mapping[name] / name)[SD.ID] for name in filenames] != chosen:
        raise RuntimeError("A saved scene does not match its selected ID")

    checks = [] if defer_sim_check else verify_simulation(stage, chosen)
    for entry, check in zip(entries, checks):
        entry.update(check)
    manifest = {
        "source": {"dataset": "Waymo Open Motion Dataset", "version": "v1.2",
                   "split": "validation", "shard": shard.name, "sha256": shard_sha256,
                   "unique_records": len(indexed)},
        "training_scenarios_checked": len(training_ids),
        "source_overlap_with_training": len(overlap),
        "selected_overlap_with_training": len(set(chosen).intersection(training_ids)),
        "excluded_validation_manifests": exclusions,
        "selected_overlap_with_excluded_validation": len(set(chosen).intersection(prior_validation_ids)),
        "sampling": {"seed": seed, "count": count,
                     "rule": "random.Random(seed).sample of sorted unique IDs after exclusions",
                     "uses_route_length_or_model_results": False},
        "verification": {"scenarionet_readbacks_passed": len(filenames),
                         "metadrive_check_deferred_to_evaluation": defer_sim_check,
                         "metadrive_resets_passed": len(checks),
                         "metadrive_zero_action_steps_passed": len(checks),
                         "short_reference_routes_below_2_m": None if defer_sim_check else sum(
                             x["reference_route_length_m"] < 2 for x in entries)},
        "scenarios": entries,
    }
    with (stage / "selection_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    stage.rename(output)
    print(json.dumps({"output": str(output), **manifest["verification"],
                      "selected": count, "source_count": len(indexed), "training_overlap": len(overlap)},
                     ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--training-db", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    parser.add_argument("--defer-sim-check", action="store_true",
                        help="Verify file format now and simulator resets during the subsequent evaluation")
    args = parser.parse_args()
    convert(args.shard.resolve(strict=True), args.training_db.resolve(strict=True),
            args.output.resolve(), count=args.count, seed=args.seed,
            exclude_manifests=[p.resolve(strict=True) for p in args.exclude_manifest],
            defer_sim_check=args.defer_sim_check)


if __name__ == "__main__":
    main()
