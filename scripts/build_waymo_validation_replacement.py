"""Keep 85 validation cases and replace 15 low-displacement diagnostic cases in a new dataset."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import pickle
import random
import shutil

from convert_waymo_validation_subset import (FRAME_CRC, index_shard, masked_crc32c, read_record,
                                             verify_simulation)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(shard, training, source_report, diagnostics, trial_manifest, output, seed):
    from metadrive.scenario import ScenarioDescription as SD
    from metadrive.scenario.parse_object_state import get_idm_route, parse_full_trajectory
    from metadrive.scenario.utils import read_dataset_summary, read_scenario_data
    from scenarionet.common_utils import save_summary_and_mapping
    from scenarionet.converter.waymo.utils import SPLIT_KEY, convert_waymo_scenario
    from scenarionet.converter.waymo.waymo_protos.scenario_pb2 import Scenario

    stage = output.with_name(output.name + ".staging")
    if output.exists() or stage.exists():
        raise FileExistsError("Destination and staging directory must be new")
    report = load_json(source_report)
    source_manifest_path = Path(report["selection_manifest"])
    source_dir = Path(report["data_dir"])
    if source_manifest_path.parent != source_dir:
        raise ValueError("Original report and manifest point to different datasets")
    manifest = load_json(source_manifest_path)
    trial = load_json(trial_manifest)
    diag = load_json(diagnostics)
    entries = manifest["scenarios"]
    old_ids = [entry["scenario_id"] for entry in entries]
    short_ids = {e["scenario_id"] for e in report["episodes"] if e["reference_route_length"] < 2}
    removed = {row["scenario_id"]: row for row in diag["cases"] if row["max_displacement_m"] <= 2}
    if (len(old_ids) != 100 or len(set(old_ids)) != 100 or len(removed) != 15 or len(short_ids) != 23
            or old_ids != [e["scenario_id"] for e in report["episodes"]]
            or {row["scenario_id"] for row in diag["cases"]} != short_ids
            or Path(diag["validation_report"]).resolve() != source_report
            or diag["checkpoint_sha256"] != report["checkpoint_sha256"]):
        raise ValueError("Original 100 cases and 15 requested exclusions do not match")
    if any(digest(source_dir / name) != sha for name, sha in report["input_file_sha256"].items()):
        raise ValueError("Original evaluation dataset was modified since the recorded run")

    training_summary, _, _ = read_dataset_summary(training)
    training_ids = {str(meta["scenario_id"]) for meta in training_summary.values()}
    trial_ids = {entry["scenario_id"] for entry in trial["scenarios"]}
    indexed, shard_hash = index_shard(shard, Scenario)
    if (shard_hash != manifest["source"]["sha256"] or shard_hash != trial["source"]["sha256"]
            or not (set(old_ids) | trial_ids) <= indexed.keys()
            or len(training_ids) != 500 or len(trial_ids) != 20):
        raise ValueError("Unexpected Waymo shard or previously used datasets")
    eligible = sorted(set(indexed) - set(old_ids) - training_ids - trial_ids)
    ordering = random.Random(seed).sample(eligible, len(eligible))
    print(f"Found {len(ordering)} unused scenes; applying the 2 m source-route rule", flush=True)

    stage.mkdir()
    old_summary, _, old_mapping = read_dataset_summary(source_dir)
    replacements = []
    rejected_short = 0
    with shard.open("rb") as stream:
        file_size = shard.stat().st_size
        for sid in ordering:
            ordinal, offset = indexed[sid]
            stream.seek(offset)
            _, payload, trailer = read_record(stream, file_size)
            if FRAME_CRC.unpack(trailer)[0] != masked_crc32c(payload):
                raise ValueError(f"Invalid Waymo payload in source record {ordinal}")
            scenario = Scenario.FromString(payload)
            if scenario.scenario_id != sid:
                raise ValueError(f"Waymo record index changed for {sid}")
            states = scenario.tracks[scenario.sdc_track_index].states
            raw_length = sum(math.hypot(b.center_x - a.center_x, b.center_y - a.center_y)
                             for a, b in zip(states, states[1:]) if a.valid and b.valid)
            if not math.isfinite(raw_length) or raw_length < 2.0:
                rejected_short += 1
                continue
            scenario.scenario_id = sid + SPLIT_KEY + shard.name
            converted = convert_waymo_scenario(scenario, version="v1.2")
            route_length = float(get_idm_route(parse_full_trajectory(converted.get_sdc_track())).length)
            if not math.isfinite(route_length) or route_length < 2.0:
                rejected_short += 1
                continue
            SD.update_summaries(converted)
            data = converted.to_dict()
            SD.sanity_check(data, check_self_type=True)
            filename = SD.get_export_file_name("waymo", "v1.2", sid)
            with (stage / filename).open("xb") as file:
                pickle.dump(data, file)
            replacements.append((dict(scenario_id=sid, source_record_index=ordinal, file=filename,
                                      frames=converted[SD.LENGTH], original_route_length_m=raw_length,
                                      reference_route_length_m=route_length), converted[SD.METADATA]))
            if len(replacements) == len(removed):
                break
    if len(replacements) != len(removed):
        raise RuntimeError("Not enough unused validation scenes with a route of at least 2 m")

    summary, mapping, selected, swaps = {}, {}, [], []
    pending = iter(replacements)
    for slot, (entry, prior_result) in enumerate(zip(entries, report["episodes"])):
        sid, filename = entry["scenario_id"], entry["file"]
        if sid in removed:
            chosen, metadata = next(pending)
            swaps.append(dict(scenario_index=slot, removed_id=sid, added_id=chosen["scenario_id"],
                              removed_diagnostic_max_displacement_m=removed[sid]["max_displacement_m"]))
        else:
            chosen = dict(entry, reference_route_length_m=prior_result["reference_route_length"])
            metadata = old_summary[filename]
            shutil.copyfile(source_dir / old_mapping[filename] / filename, stage / filename)
            if digest(stage / filename) != report["input_file_sha256"][filename]:
                raise RuntimeError(f"Retained scene failed byte-for-byte check: {sid}")
        selected.append(chosen)
        summary[chosen["file"]] = metadata
        mapping[chosen["file"]] = ""

    ids = [entry["scenario_id"] for entry in selected]
    if len(set(ids)) != 100 or (set(ids) & (training_ids | trial_ids | removed.keys())):
        raise RuntimeError("Unexpected scenario overlap in replacement dataset")
    save_summary_and_mapping(stage / SD.DATASET.SUMMARY_FILE, stage / SD.DATASET.MAPPING_FILE, summary, mapping)
    _, filenames, saved_mapping = read_dataset_summary(stage)
    if [read_scenario_data(stage / saved_mapping[name] / name)[SD.ID] for name in filenames] != ids:
        raise RuntimeError("Dataset index and scenario IDs do not match")
    positions = [swap["scenario_index"] for swap in swaps]
    for check in verify_simulation(stage, ids, indices=positions):
        entry = selected[check["scenario_index"]]
        if check["reference_route_length_m"] < 2 or not math.isclose(
                entry["reference_route_length_m"], check["reference_route_length_m"], rel_tol=1e-6):
            raise RuntimeError(f"Replacement reference route length did not verify: {entry['scenario_id']}")

    result = dict(source=manifest["source"], cohort_type="outcome_selected_replacement_diagnostic",
                  eligible_as_unfiltered_validation=False, training_scenarios_checked=len(training_ids),
                  selected_overlap_with_training=0, selected_overlap_with_excluded_validation=0,
                  prior_trial_manifest=str(trial_manifest), original_100_manifest=str(source_manifest_path),
                  original_100_report=str(source_report), original_100_report_sha256=digest(source_report),
                  diagnostic_report=str(diagnostics), diagnostic_report_sha256=digest(diagnostics),
                  sampling=dict(count=100, seed=seed, retained=85, replaced=15,
                                uses_route_length_or_model_results=True,
                                removal_rule="23 short-reference observation cases; maximum TD3 displacement <= 2 m",
                                replacement_rule="Fixed random ordering of unused shard records; raw and simulator routes >= 2 m; no policy rollout used",
                                unused_pool=len(ordering), rejected_short_before_fill=rejected_short),
                  verification=dict(scenarionet_readbacks_passed=100, retained_files_byte_identical=85,
                                    new_metadrive_reset_step_passed=15, short_routes_remaining=sum(
                                        entry["reference_route_length_m"] < 2 for entry in selected)),
                  replacements=swaps, scenarios=selected)
    with (stage / "selection_manifest.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    stage.rename(output)
    print(json.dumps(dict(output=str(output), verification=result["verification"],
                          replacements=positions)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("shard", "training", "source-report", "diagnostics", "trial-manifest", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    build(*(path.resolve(strict=True) for path in (
        args.shard, args.training, args.source_report, args.diagnostics, args.trial_manifest)),
          args.output.resolve(), args.seed)


if __name__ == "__main__":
    main()
