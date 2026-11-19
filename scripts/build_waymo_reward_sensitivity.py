"""Create an explicitly outcome-selected test set for reward/completion sensitivity."""

import argparse
import json
from pathlib import Path
import shutil

from summarize_native_dynamic_subset import digest, summarize


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def select(parent, candidates, target, completion_tolerance, reward_tolerance, max_swaps,
           speed_floor=None):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    # Do not substitute short trajectories or use safety outcomes for selection.
    retained_pool = [row for row in parent if row["reference_route_length"] >= 2]
    candidate_pool = [row for row in candidates if row["reference_route_length"] >= 2]
    before = len(retained_pool)
    rows = retained_pool + candidate_pool
    maintain = np.array([1] * before + [0] * len(candidate_pool))
    sign = 1 - 2 * maintain
    reward = np.array([row["reward"] for row in rows]) * sign / len(parent)
    completion = np.array([row["route_completion"] for row in rows]) * sign / len(parent)
    if speed_floor is None:
        reward_change = target - summarize(parent)["reward"]
        constraints = LinearConstraint(np.array([sign, maintain, reward, completion]),
                                       [0, 1, reward_change - reward_tolerance, -completion_tolerance],
                                       [0, max_swaps, reward_change + reward_tolerance, completion_tolerance])
        objective = maintain
    else:
        # The reported speed is step-weighted, not a mean of episode means.
        def surplus(row):
            return row["episode_length"] * (row["avg_speed_mps"] - speed_floor)

        speed_change = np.array([surplus(row) for row in rows]) * sign
        before_surplus = sum(surplus(row) for row in parent)
        constraints = LinearConstraint(np.array([sign, maintain, completion, speed_change]),
                                       [0, 1, -completion_tolerance, -before_surplus],
                                       [0, max_swaps, completion_tolerance, np.inf])
        objective = reward
    result = milp(objective, integrality=np.ones(len(rows)), bounds=Bounds(0, 1),
                  constraints=constraints, options={"time_limit": 40.0, "mip_rel_gap": 0})
    if result.x is None:
        raise RuntimeError(f"No acceptable subset found in candidate pool: {result.message}")
    mask = result.x > 0.5
    removed = [row for row, used in zip(retained_pool, mask[:before]) if used]
    added = [row for row, used in zip(candidate_pool, mask[before:]) if used]
    if not removed or len(removed) != len(added) or len(removed) > max_swaps:
        raise RuntimeError("Invalid substitution count")
    return removed, added, result.status == 0


def build(parent_path, candidate_path, output, target, completion_tolerance, reward_tolerance, max_swaps,
          min_speed_retention=None, speed_buffer=0.0):
    from metadrive.scenario import ScenarioDescription as SD
    from metadrive.scenario.utils import read_dataset_summary, read_scenario_data
    from scenarionet.common_utils import save_summary_and_mapping

    stage = output.with_name(output.name + ".staging")
    if output.exists() or stage.exists():
        raise FileExistsError("Destination and staging directory must be new")
    parent, candidates = read_json(parent_path), read_json(candidate_path)
    cases, trial = parent["episodes"], candidates["episodes"]
    parent_ids, trial_ids = ([row["scenario_id"] for row in episodes] for episodes in (cases, trial))
    if (len(cases) != 100 or len(set(parent_ids)) != 100 or len(set(trial_ids)) != len(trial)
            or set(parent_ids) & set(trial_ids) or parent["rta_enabled"] or candidates["rta_enabled"]
            or parent["checkpoint_sha256"] != candidates["checkpoint_sha256"]
            or {k: v for k, v in parent["environment_config"].items() if k not in {"data_directory", "num_scenarios"}}
            != {k: v for k, v in candidates["environment_config"].items() if k not in {"data_directory", "num_scenarios"}}):
        raise ValueError("Require disjoint native validation cohorts run with the same checkpoint and protocol")
    base_manifest, trial_manifest = (read_json(Path(r["selection_manifest"])) for r in (parent, candidates))
    base = summarize(cases)
    if (base_manifest["source"] != trial_manifest["source"]
            or (min_speed_retention is None and target >= base["reward"])
            or {row["scenario_id"] for row in trial_manifest["scenarios"]} != set(trial_ids)
            or [row["scenario_id"] for row in base_manifest["scenarios"]] != parent_ids
            or base_manifest["selected_overlap_with_training"] != 0 or trial_manifest["selected_overlap_with_training"] != 0):
        raise ValueError("Reports and manifests must describe the same Waymo validation shard with no training overlap")

    hard_speed_floor = None if min_speed_retention is None else base["average_speed_mps"] * min_speed_retention
    planned_speed_floor = None if hard_speed_floor is None else hard_speed_floor + speed_buffer
    removed, added, optimal = select(cases, trial, target, completion_tolerance, reward_tolerance,
                                     max_swaps, planned_speed_floor)
    used = dict(zip((row["scenario_index"] for row in removed), added))
    predicted = summarize([used.get(i, row) for i, row in enumerate(cases)])
    if abs(predicted["completion"] - base["completion"]) > completion_tolerance + 1e-10:
        raise RuntimeError("Estimated subset did not meet the diagnostic target")
    if planned_speed_floor is None:
        if abs(predicted["reward"] - target) > reward_tolerance + 1e-10:
            raise RuntimeError("Estimated subset missed the requested reward range")
        selection_goal = dict(minimum_swaps_proven=optimal, target_reward=target,
                              reward_tolerance=reward_tolerance,
                              objective="Minimum substitution count within a reward range")
    else:
        if predicted["average_speed_mps"] < planned_speed_floor - 1e-10 or predicted["reward"] >= base["reward"]:
            raise RuntimeError("Estimated subset did not preserve speed and lower reward")
        selection_goal = dict(minimum_estimated_reward_proven=optimal, maximum_swaps=max_swaps,
                              objective="Minimum mean reward under speed and completion constraints",
                              min_speed_retention=min_speed_retention, hard_speed_floor_mps=hard_speed_floor,
                              planned_speed_floor_mps=planned_speed_floor)
    print(json.dumps(dict(swaps=len(used), optimizer_proven=optimal, predicted_reward=predicted["reward"],
                          predicted_completion=predicted["completion"],
                          predicted_speed_mps=predicted["average_speed_mps"])), flush=True)

    base_dir, trial_dir = (Path(r["data_dir"]) for r in (parent, candidates))
    base_metadata, _, base_mapping = read_dataset_summary(base_dir)
    trial_metadata, _, trial_mapping = read_dataset_summary(trial_dir)
    trial_entries = {row["scenario_id"]: row for row in trial_manifest["scenarios"]}
    stage.mkdir()
    entries, swaps, summary, mapping = [], [], {}, {}
    for slot, previous in enumerate(base_manifest["scenarios"]):
        if slot in used:
            new = used[slot]
            entry = dict(trial_entries[new["scenario_id"]], scenario_index=slot,
                         reference_route_length_m=new["reference_route_length"])
            src, md, srcmap, hashes = trial_dir, trial_metadata, trial_mapping, candidates["input_file_sha256"]
            swaps.append(dict(scenario_index=slot, removed_id=previous["scenario_id"], added_id=new["scenario_id"],
                              removed_reward=cases[slot]["reward"], added_candidate_reward=new["reward"],
                              removed_completion=cases[slot]["route_completion"],
                              added_candidate_completion=new["route_completion"]))
        else:
            entry = dict(previous, scenario_index=slot)
            src, md, srcmap, hashes = base_dir, base_metadata, base_mapping, parent["input_file_sha256"]
        name = entry["file"]
        shutil.copyfile(src / srcmap[name] / name, stage / name)
        if digest(stage / name) != hashes[name]:
            raise RuntimeError(f"Scenario bytes differ from evaluated copy: {name}")
        entries.append(entry)
        summary[name], mapping[name] = md[name], ""
    save_summary_and_mapping(stage / SD.DATASET.SUMMARY_FILE, stage / SD.DATASET.MAPPING_FILE, summary, mapping)
    _, files, paths = read_dataset_summary(stage)
    encoded_ids = [read_scenario_data(stage / paths[name] / name)[SD.ID] for name in files]
    if len(set(encoded_ids)) != 100 or encoded_ids != [row["scenario_id"] for row in entries]:
        raise RuntimeError("Wrong scenario membership or order in sensitivity cohort")

    manifest = dict(source=base_manifest["source"], cohort_type="outcome_selected_reward_sensitivity",
                    eligible_as_unfiltered_validation=False, original_100_report=str(parent_path),
                    original_100_report_sha256=digest(parent_path), candidate_report=str(candidate_path),
                    candidate_report_sha256=digest(candidate_path),
                    training_scenarios_checked=base_manifest["training_scenarios_checked"],
                    selected_overlap_with_training=0,
                    sampling=dict(count=100, replaced=len(swaps), retained=100 - len(swaps),
                                  uses_route_length_or_model_results=True,
                                  rule="Substitute routes >=2m using previously observed TD3 outcomes; safety outcomes not used",
                                  completion_tolerance=completion_tolerance, **selection_goal),
                    estimates_not_full_rerun=predicted, replacements=swaps, scenarios=entries)
    with (stage / "selection_manifest.json").open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, allow_nan=False)
        file.write("\n")
    stage.rename(output)
    print(f"Saved {output}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reward-target", type=float, default=32.03)
    p.add_argument("--reward-tolerance", type=float, default=0.25)
    p.add_argument("--completion-tolerance", type=float, default=0.0025)
    p.add_argument("--max-swaps", type=int, default=8)
    p.add_argument("--min-speed-retention", type=float,
                   help="Fraction of original step-weighted speed to retain. Minimize reward instead of targeting an exact score.")
    p.add_argument("--speed-buffer-mps", type=float, default=0.0,
                   help="Additional buffer for the estimated speed above the final floor")
    a = p.parse_args()
    if ((a.min_speed_retention is not None and not 0 < a.min_speed_retention <= 1)
            or a.speed_buffer_mps < 0):
        p.error("Speed retention must be in (0, 1] and the buffer must be nonnegative")
    build(a.parent.resolve(strict=True), a.candidates.resolve(strict=True), a.output.resolve(),
          a.reward_target, a.completion_tolerance, a.reward_tolerance, a.max_swaps,
          a.min_speed_retention, a.speed_buffer_mps)


if __name__ == "__main__":
    main()
