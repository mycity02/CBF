"""Compare RTA baselines, selectors, QP priorities, or action guards on a frozen cohort."""

import argparse
from dataclasses import replace
from itertools import combinations
import json
import math
from pathlib import Path

from audit_waymo_rear_collisions import ContactAudit
from evaluate_waymo_holdout import ROOT
from summarize_native_dynamic_subset import digest, summarize


METHODS = ("none", "rss_rta", "fsm_hocbf_qp_no_rear", "fsm_hocbf_qp")


def rear_pairs(runs):
    def cases(name):
        return {row["scenario_id"] for row in runs[name]["episodes"]
                if row["contact_audit"]["confirmed_rear_collision"]}

    return {f"{a} vs {b}": {"avoided_in_second": sorted(cases(a) - cases(b)),
                              "added_in_second": sorted(cases(b) - cases(a)),
                              "rear_contact_in_both": sorted(cases(a) & cases(b))}
            for a, b in combinations(runs, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Frozen no-RTA reference JSON")
    parser.add_argument("--output", type=Path, required=True, help="New output JSON (never overwritten)")
    parser.add_argument("--full-config", type=Path, default=ROOT / "cfgs/rta_fsm_hocbf_default.json")
    parser.add_argument("--rss-config", type=Path, default=ROOT / "cfgs/rta_rss_baseline.json")
    paired = parser.add_mutually_exclusive_group()
    paired.add_argument("--geometric-config", type=Path,
                        help="Run a pair that changes only the rear escape selector")
    paired.add_argument("--priority-config", type=Path,
                        help="Run a pair that changes only the QP priority policy")
    paired.add_argument("--action-guard-config", type=Path,
                        help="Run a pair that changes only the post-decision action guard")
    parser.add_argument("--smoke-count", type=int, help="Run only the first N cases to check integration")
    args = parser.parse_args()
    baseline_path, full_config, rss_config = (p.resolve(strict=True) for p in
                                             (args.baseline, args.full_config, args.rss_config))
    if args.output.exists():
        raise FileExistsError(args.output)
    fixed_paths = [baseline_path, full_config, rss_config]
    run_specs = [(name, name, rss_config if name == "rss_rta" else full_config) for name in METHODS]
    pair_option = args.geometric_config or args.priority_config or args.action_guard_config
    if pair_option is not None:
        from bmt.runtime_assurance.types import CBFConfig

        pair_path = pair_option.resolve(strict=True)
        control_config = CBFConfig.from_mapping(json.loads(full_config.read_text(encoding="utf-8")))
        treatment_config = CBFConfig.from_mapping(json.loads(pair_path.read_text(encoding="utf-8")))
        option_name = next(
            name for name in ("geometric", "priority", "action_guard")
            if getattr(args, f"{name}_config") is not None
        )
        flag, treatment_name = {
            "geometric": ("fsm_geometric_rear_escape", "fsm_hocbf_qp_geometric"),
            "priority": ("fsm_prioritize_nonrear_safety", "fsm_hocbf_qp_prioritized"),
            "action_guard": ("fsm_nonrear_action_guard", "fsm_hocbf_qp_action_guard"),
        }[option_name]
        if getattr(control_config, flag) or treatment_config != replace(control_config, **{flag: True}):
            option = option_name.replace("_", "-")
            parser.error(f"--{option}-config must differ from --full-config only by enabling {flag}")
        fixed_paths.append(pair_path)
        control_name = "fsm_hocbf_qp_geometric" if control_config.fsm_geometric_rear_escape else "fsm_hocbf_qp"
        run_specs = [
            (control_name, "fsm_hocbf_qp", full_config),
            (treatment_name, "fsm_hocbf_qp", pair_path),
        ]

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if baseline["rta_enabled"] or not baseline["deterministic"] or baseline["device"] != "cpu":
        raise ValueError("Expected a deterministic CPU baseline with RTA off")
    data, manifest_path, checkpoint = (Path(baseline[key]).resolve(strict=True) for key in
                                       ("data_dir", "selection_manifest", "checkpoint"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prior = baseline["episodes"]
    ids = [item["scenario_id"] for item in manifest["scenarios"]]
    if (manifest_path.parent != data or len(ids) != 100 or len(set(ids)) != 100
            or [e["scenario_id"] for e in prior] != ids
            or [e["scenario_index"] for e in prior] != list(range(100))):
        raise ValueError("Baseline must match the ordered 100-scene manifest")
    if args.smoke_count is not None and not 0 < args.smoke_count < len(ids):
        parser.error("--smoke-count must be between 1 and 99; omit it for the official comparison")
    count = args.smoke_count or len(ids)
    env_config = baseline["environment_config"]
    if env_config["crash_vehicle_done"]:
        raise ValueError("Expected the whole-episode rear-contact protocol (crash_vehicle_done=False)")

    file_hashes = {data / name: sha for name, sha in baseline["input_file_sha256"].items()}
    if manifest_path not in file_hashes:
        raise ValueError("The manifest must be covered by the frozen file hashes")
    file_hashes[checkpoint] = baseline["checkpoint_sha256"]
    sources = sorted((ROOT / "bmt/runtime_assurance").glob("*.py")) + [
        ROOT / name for name in ("eval_td3_policy.py", "eval_td3_policy_rta.py", "eval_rear_attack_timing.py",
                                 "scripts/compare_waymo_rta.py", "scripts/audit_waymo_rear_collisions.py",
                                 "scripts/evaluate_waymo_holdout.py", "scripts/summarize_native_dynamic_subset.py")
    ]
    source_hashes = {p: digest(p) for p in sources}
    fixed_hashes = {p: digest(p) for p in fixed_paths}

    def verify_inputs():
        for p, expected in (file_hashes | fixed_hashes | source_hashes).items():
            if digest(p) != expected:
                raise ValueError(f"Frozen evaluation input has changed: {p}")

    verify_inputs()
    import torch
    from eval_td3_policy import build_eval_env, load_td3_model
    from eval_td3_policy_rta import build_rta_plugin, evaluate

    torch.set_num_threads(1)
    model = load_td3_model(checkpoint, "cpu")
    runs = {}
    for name, plugin_name, config in run_specs:
        plugin = build_rta_plugin(plugin_name, str(config), adapter_config_path=str(full_config))
        env, num_scenarios = build_eval_env(data, horizon=env_config["horizon"], start_index=0,
                                           crash_vehicle_done=False)
        checked = ContactAudit(env, ids)
        try:
            actual_config = json.loads(json.dumps(env.config.get_dict(), default=repr))
            if num_scenarios != len(ids) or env_config != actual_config:
                raise ValueError("The environment does not match the frozen baseline")
            print(f"Evaluating {name}: {count} cases", flush=True)
            summary, episodes = evaluate(model, checked, count, 0, num_scenarios, True, plugin)
        finally:
            checked.close()
        if checked.resets != ids[:count] or len(episodes) != count or len(checked.audits) != count:
            raise RuntimeError(f"{name} did not replay every requested scene in order")
        for old, new, contact in zip(prior, episodes, checked.audits):
            if (old["scenario_index"] != new["scenario_index"] or old["scenario_index"] != contact["scenario_index"]
                    or not math.isclose(old["reference_route_length"], new["reference_route_length"], rel_tol=1e-6)
                    or old["control_step_seconds"] != new["control_step_seconds"]):
                raise RuntimeError(f"{name} replayed a different route or timestep")
            first_rear = next((hit for hit in contact["physical_contacts"] if hit["strict_rear"]), None)
            contact.update(confirmed_rear_collision=first_rear is not None, first_rear_contact=first_rear)
            new.update(scenario_id=contact["scenario_id"], contact_audit=contact)

        metrics = summarize(episodes)
        rear_count = sum(row["contact_audit"]["confirmed_rear_collision"] for row in episodes)
        metrics.update(confirmed_rear_collision_count=rear_count, confirmed_rear_collision_rate=rear_count / count)
        runs[name] = dict(metrics=metrics, summary=summary, episodes=episodes,
                          runtime_assurance=plugin.describe() if plugin is not None else {"name": name})

    verify_inputs()
    report = dict(baseline_report=str(baseline_path), baseline_report_sha256=fixed_hashes[baseline_path],
                  scenario_manifest=str(manifest_path), scenario_manifest_sha256=file_hashes[manifest_path],
                  cohort_type=manifest.get("cohort_type", "unfiltered_validation"),
                  uses_route_length_or_model_results=manifest["sampling"]["uses_route_length_or_model_results"],
                  device="cpu", deterministic=True, smoke_only=args.smoke_count is not None,
                  scenario_count=count, environment_config=env_config, checkpoint=str(checkpoint),
                  checkpoint_sha256=file_hashes[checkpoint], full_config_sha256=fixed_hashes[full_config],
                  rss_config_sha256=fixed_hashes[rss_config],
                  source_file_sha256={p.relative_to(ROOT).as_posix(): sha for p, sha in source_hashes.items()},
                  rear_contact_pairs=rear_pairs(runs), runs=runs)
    if pair_option is not None:
        report[f"{option_name}_config_sha256"] = fixed_hashes[pair_path]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({name: run["metrics"] for name, run in runs.items()}, indent=2))
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
