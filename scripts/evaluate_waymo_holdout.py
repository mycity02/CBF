"""Evaluate a frozen native Waymo validation selection with TD3 and RTA off."""

import argparse
import json
import math
from pathlib import Path
import sys

from summarize_native_dynamic_subset import digest, summarize


ROOT = Path(__file__).resolve().parents[1]


class CheckedScenarios:
    def __init__(self, env, ids):
        self.env = env
        self.ids = ids
        self.resets = []

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, *, seed):
        observation, info = self.env.reset(seed=seed)
        actual = self.env.engine.data_manager.current_scenario_id
        if seed != len(self.resets) or actual != self.ids[seed]:
            raise RuntimeError(f"Scenario index or ID mismatch: {seed} read {actual}")
        self.resets.append(actual)
        return observation, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "checkpoint", "reference-report", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    diagnostic = parser.add_mutually_exclusive_group()
    diagnostic.add_argument("--replacement-diagnostic", action="store_true",
                            help="Evaluate the verified 85+15 derivative against its original report")
    diagnostic.add_argument("--reward-sensitivity", action="store_true",
                            help="Evaluate the outcome-selected reward sensitivity cohort against its parent")
    args = parser.parse_args()
    data, checkpoint, previous = (p.resolve(strict=True) for p in
                                  (args.data_dir, args.checkpoint, args.reference_report))
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    manifest_path = data / "selection_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest["scenarios"]
    ids = [item["scenario_id"] for item in entries]
    if (len(set(ids)) != len(ids) or len(ids) != manifest["sampling"]["count"]
            or manifest["source"]["split"] != "validation"
            or manifest["training_scenarios_checked"] <= 0
            or manifest["selected_overlap_with_training"] != 0
            or manifest.get("selected_overlap_with_excluded_validation", 0) != 0):
        raise ValueError("Expected a frozen, disjoint validation selection")
    replacement = args.replacement_diagnostic or args.reward_sensitivity
    if bool(manifest["sampling"]["uses_route_length_or_model_results"]) != replacement:
        raise ValueError("Outcome-selected datasets require explicit --replacement-diagnostic")

    model_hash = digest(checkpoint)
    old = json.loads(previous.read_text(encoding="utf-8"))
    old_model_hash = (old["checkpoint_sha256"] if replacement
                      else old["reproducibility"]["checkpoint_sha256"])
    if (old["rta_enabled"] or old["environment_config"]["crash_vehicle_done"]
            or old_model_hash != model_hash):
        raise ValueError("Reference must match the checkpoint and base evaluation protocol")
    files = [item["file"] for item in entries] + ["dataset_summary.pkl", "dataset_mapping.pkl",
                                                  manifest_path.name]
    hashes = {name: digest(data / name) for name in files}
    if replacement:
        expected_type = ("outcome_selected_reward_sensitivity" if args.reward_sensitivity
                         else "outcome_selected_replacement_diagnostic")
        expected_swaps = manifest["sampling"]["replaced"] if args.reward_sensitivity else 15
        if (manifest["cohort_type"] != expected_type
                or manifest["original_100_report_sha256"] != digest(previous)):
            raise ValueError("Replacement dataset does not match the supplied original report")
        prior_ids = [row["scenario_id"] for row in old["episodes"]]
        swaps = {row["scenario_index"]: (row["removed_id"], row["added_id"])
                 for row in manifest["replacements"]}
        differences = {i: (before, after) for i, (before, after) in enumerate(zip(prior_ids, ids))
                       if before != after}
        if (len(prior_ids) != len(ids) or len(ids) != 100 or not 0 < expected_swaps < 100
                or len(swaps) != expected_swaps or swaps != differences):
            raise ValueError("Recorded replacements do not match the actual replacement indices")
        retained = [i for i in range(len(ids)) if i not in swaps]
        if any(hashes[entries[i]["file"]] != old["input_file_sha256"][entries[i]["file"]]
               for i in retained):
            raise ValueError("A retained scene differs from its original bytes")
    sys.path.insert(0, str(ROOT))
    import torch
    from eval_td3_policy import build_eval_env, load_td3_model
    from eval_td3_policy_rta import evaluate

    torch.set_num_threads(1)
    model = load_td3_model(checkpoint, "cpu")
    env, count = build_eval_env(data, horizon=100, crash_vehicle_done=False)
    checked = CheckedScenarios(env, ids)
    try:
        config = json.loads(json.dumps(env.config.get_dict(), default=repr))
        old_config = old["environment_config"]
        differing = {key for key in config.keys() | old_config.keys()
                     if config.get(key) != old_config.get(key)}
        if count != len(ids) or differing - {"data_directory", "num_scenarios"}:
            raise RuntimeError(f"Unexpected scenario count or protocol difference: {count}, {differing}")
        print(f"Evaluating {count} scenarios with the reference settings", flush=True)
        summary, episodes = evaluate(model, checked, count, 0, count, True, None)
    finally:
        env.close()

    if checked.resets != ids or len(episodes) != count or summary["rta_enabled"]:
        raise RuntimeError("Incomplete or incorrect evaluation")
    for scene_id, entry in zip(ids, episodes):
        entry["scenario_id"] = scene_id
        length = entry["reference_route_length"]
        if length is None or not math.isfinite(length):
            raise RuntimeError(f"Missing or invalid reference route length: {scene_id}")

    if digest(checkpoint) != model_hash or any(digest(data / name) != sha for name, sha in hashes.items()):
        raise RuntimeError("Checkpoint or evaluation data changed during the run")

    def groups(rows):
        short = [row for row in rows if row["reference_route_length"] < 2.0]
        remaining = [row for row in rows if row["reference_route_length"] >= 2.0]
        return dict(all=summarize(rows), reference_lt_2m=summarize(short) if short else None,
                    reference_ge_2m=summarize(remaining) if remaining else None)

    if args.reward_sensitivity:
        comparison = dict(parent_100=groups(old["episodes"]), sensitivity_100=groups(episodes),
                          removed=summarize([old["episodes"][i] for i in swaps]),
                          added=summarize([episodes[i] for i in swaps]),
                          retained_before=summarize([old["episodes"][i] for i in retained]),
                          retained_after=summarize([episodes[i] for i in retained]))
    elif replacement:
        comparison = dict(original_100=groups(old["episodes"]), replacement_100=groups(episodes),
                          removed_15=summarize([old["episodes"][i] for i in swaps]),
                          added_15=summarize([episodes[i] for i in swaps]),
                          retained_85_before=summarize([old["episodes"][i] for i in retained]),
                          retained_85_after=summarize([episodes[i] for i in retained]))
    else:
        comparison = dict(validation=groups(episodes), previous_in_sample=groups(old["episodes"]))
    report = dict(checkpoint=str(checkpoint), checkpoint_sha256=model_hash, data_dir=str(data),
                  selection_manifest=str(manifest_path), reference_report=str(previous),
                  reference_report_sha256=digest(previous), input_file_sha256=hashes,
                  environment_config=config, environment_differences=sorted(differing),
                  deterministic=True, device="cpu", evaluated_scenarios=count, rta_enabled=False,
                  cohort_type=manifest.get("cohort_type", "unfiltered_validation"),
                  eligible_as_unfiltered_validation=not replacement,
                  short_routes_retained=not replacement, summary=summary, comparison=comparison, episodes=episodes)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "results.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(comparison, indent=2, allow_nan=False))
    print(f"Saved {output / 'results.json'}")


if __name__ == "__main__":
    main()
