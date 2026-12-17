"""Run and audit one arm of the frozen native Waymo holdout comparison."""
from __future__ import annotations

import argparse
import json
from importlib.metadata import version
import math
from pathlib import Path

from audit_waymo_rear_collisions import ContactAudit
from compare_waymo_rta import METHODS, rear_pairs
from evaluate_waymo_holdout import ROOT
from summarize_native_dynamic_subset import digest, summarize

REFERENCE = ROOT / "analysis_outputs/waymo_action_guard_four_way_100.json"
FULL = ROOT / "cfgs/rta_fsm_hocbf_geometric_guard.json"
RSS = ROOT / "cfgs/rta_rss_baseline.json"
NO_FSM = "hocbf_qp_no_fsm"


def save_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def contact_events(audit):
    hits = audit["physical_contacts"]
    first_by_vehicle = {}
    for hit in hits:
        first_by_vehicle.setdefault(hit["vehicle_id"], hit)
    front = any(h["ego_contact_longitudinal_m"] >= .35 * h["ego_length_m"]
                for h in first_by_vehicle.values())
    side = any(abs(h["ego_contact_longitudinal_m"]) < .35 * h["ego_length_m"]
               for h in first_by_vehicle.values())
    return dict(front=front, side=side, front_or_side=front or side,
                rear=any(h["strict_rear"] for h in hits),
                first_contact_rear=bool(hits and hits[0]["strict_rear"]),
                no_located_vehicle_contact=bool(audit["native_vehicle_collision_steps"] and not hits))


def run(data, method, output, manifest_sha256, *, qp_sha256=None):
    import torch
    from eval_td3_policy import build_eval_env, load_td3_model
    from eval_td3_policy_rta import build_rta_plugin, evaluate

    if output.exists():
        raise FileExistsError(output)
    manifest = data / "selection_manifest.json"
    m = json.loads(manifest.read_bytes())
    rows = m["scenarios"]
    ids = [row["scenario_id"] for row in rows]
    n = len(ids)
    if (digest(manifest) != manifest_sha256 or n != 100 or len(set(ids)) != n
            or m["cohort_type"] != "native_route_eligible_holdout"
            or m["sampling"]["uses_model_results"] or m["sampling"]["trajectory_edits"]
            or m["selected_overlap_with_training"] or m["selected_overlap_with_excluded_validation"]
            or m["verification"]["metadrive_zero_action_steps_passed"] != n
            or [r["scenario_index"] for r in rows] != list(range(n))):
        raise ValueError("Expected the unchanged, technically verified, disjoint 100-scene batch")
    protocol = json.loads(REFERENCE.read_bytes())
    checkpoint = Path(protocol["checkpoint"])
    expected_hashes = {
        manifest: manifest_sha256, checkpoint: protocol["checkpoint_sha256"],
        FULL: protocol["full_config_sha256"], RSS: protocol["rss_config_sha256"],
        **{ROOT / rel: value for rel, value in protocol["source_file_sha256"].items()},
    }
    if qp_sha256 is not None:
        # Allow a pinned solver-only comparison, never a blanket source bypass.
        expected_hashes[ROOT / "bmt/runtime_assurance/qp.py"] = qp_sha256.lower()
    inputs = [REFERENCE, Path(__file__), data / "dataset_summary.pkl", data / "dataset_mapping.pkl"]
    if method == NO_FSM:
        inputs.append(ROOT / "bmt/runtime_assurance/fsm_ablation.py")
    inputs += [data / row["file"] for row in rows]
    hashes = {p: digest(p) for p in (set(inputs) | expected_hashes.keys())}
    if any(hashes[p] != h for p, h in expected_hashes.items()):
        raise RuntimeError("Checkpoint, configurations or archived evaluator code changed")
    old_ids = {e["scenario_id"] for e in protocol["runs"]["none"]["episodes"]}
    if old_ids.intersection(ids):
        raise RuntimeError("Selected scenes overlap the archived 100-scene experiment")
    expected_config = dict(protocol["environment_config"], data_directory=str(data))
    torch.set_num_threads(1)
    model = load_td3_model(checkpoint, "cpu")
    if method == NO_FSM:
        # Keep the archived evaluator, controller and four original arms intact.
        from bmt.runtime_assurance.fsm_ablation import NoFSMHOCBFPlugin
        from bmt.runtime_assurance.types import CBFConfig
        plugin = NoFSMHOCBFPlugin(CBFConfig.from_mapping(json.loads(FULL.read_bytes())))
    else:
        plugin = build_rta_plugin(method, str(RSS if method == "rss_rta" else FULL),
                                  adapter_config_path=str(FULL))
    env, count = build_eval_env(data, horizon=expected_config["horizon"], crash_vehicle_done=False)
    checked = ContactAudit(env, ids)
    try:
        config = json.loads(json.dumps(env.config.get_dict(), default=repr))
        if count != n or config != expected_config:
            raise RuntimeError(f"Unexpected environment settings: "
                               f"{[key for key in config if config[key] != expected_config.get(key)]}")
        print(f"{method}: evaluating {n} fixed scenes", flush=True)
        summary, episodes = evaluate(model, checked, n, 0, n, True, plugin)
    finally:
        checked.close()

    if checked.resets != ids or len(episodes) != n or len(checked.audits) != n:
        raise RuntimeError("Episode records are incomplete or out of order")
    for idx, (row, ep, audit) in enumerate(zip(rows, episodes, checked.audits)):
        if (ep["scenario_index"] != idx or audit["scenario_index"] != idx
                or audit["scenario_id"] != ids[idx]
                or not math.isclose(ep["reference_route_length"], row["reference_route_length_m"], rel_tol=1e-6)
                or ep["control_step_seconds"] != 0.1):
            raise RuntimeError(f"Scene, route, or control period mismatch at index {idx}")
        hits = audit["physical_contacts"]
        first_rear = next((hit for hit in hits if hit["strict_rear"]), None)
        audit.update(confirmed_rear_collision=first_rear is not None, first_rear_contact=first_rear)
        ep.update(scenario_id=ids[idx], contact_audit=audit, events=contact_events(audit))
    if any(digest(p) != h for p, h in hashes.items()):
        raise RuntimeError("Inputs changed while evaluating the frozen manifest")
    metrics = summarize(episodes)
    for event in episodes[0]["events"]:
        metrics[f"{event}_scenes"] = sum(ep["events"][event] for ep in episodes)
    metrics["infeasible_steps"] = sum(ep.get("rta_infeasible_steps", 0) for ep in episodes)
    metrics["evaluated_control_steps"] = sum(ep["episode_length"] for ep in episodes)
    metrics["one_step_arrivals"] = sum(ep["arrive_dest"] and ep["episode_length"] == 1 for ep in episodes)
    save_new(output, dict(
        method=method, cohort_type=m["cohort_type"], manifest=str(manifest), manifest_sha256=manifest_sha256,
        device="cpu", deterministic=True, environment_config=config, metadrive=version("metadrive-simulator"),
        input_hashes={str(p): h for p, h in hashes.items()},
        runtime_assurance=plugin.describe() if plugin else dict(name=method),
        metrics=metrics, summary=summary, episodes=episodes,
    ))
    print(f"{method}: {json.dumps(metrics)}", flush=True)


def combine(folder):
    runs = {}
    for method in METHODS:
        run_data = json.loads((folder / f"{method}.json").read_bytes())
        if run_data["method"] != method:
            raise ValueError(f"Incorrect arm: {method}")
        if runs:
            ref = runs["none"]
            for key in ("manifest_sha256", "input_hashes", "environment_config", "device", "metadrive"):
                if run_data[key] != ref[key]:
                    raise ValueError(f"Arm {method} differs in {key}")
            if [row["scenario_id"] for row in run_data["episodes"]] != [row["scenario_id"] for row in ref["episodes"]]:
                raise ValueError(f"Arm {method} differs in episode order")
        runs[method] = run_data
    baseline, full = runs["none"]["episodes"], runs["fsm_hocbf_qp"]["episodes"]
    rear_cases = []
    for b, f in zip(baseline, full):
        if not (b["events"]["rear"] or f["events"]["rear"]):
            continue
        details = dict(scenario_index=b["scenario_index"], scenario_id=b["scenario_id"])
        for label, e in (("baseline", b), ("full", f)):
            hit = e["contact_audit"]["first_rear_contact"]
            details[label] = dict(first_rear_step=hit["step"] if hit else None,
                                  steps=e["episode_length"], collision=e["collision"],
                                  front=e["events"]["front"], side=e["events"]["side"],
                                  out_of_road=e["out_of_road"], arrived=e["arrive_dest"])
        rear_cases.append(details)
    metrics = {method: data["metrics"] for method, data in runs.items()}
    save_new(folder / "paired_summary.json", dict(
        manifest=runs["none"]["manifest"], manifest_sha256=runs["none"]["manifest_sha256"],
        execution_mode="parallel_cpu_workers", timing_comparison_valid=False,
        metrics=metrics, rear_contact_pairs=rear_pairs(runs), rear_cases=rear_cases,
        per_arm_report_sha256={method: digest(folder / f"{method}.json") for method in METHODS},
    ))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--qp-sha256", help="Pin a candidate qp.py instead of the archived solver")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--arm", choices=[*METHODS, NO_FSM])
    mode.add_argument("--summarize", action="store_true", help="Combine the original four arms only")
    args = parser.parse_args()
    if args.summarize:
        combine(args.folder.resolve(strict=True))
    else:
        if args.data is None or args.manifest_sha256 is None:
            parser.error("--arm requires --data and --manifest-sha256")
        args.folder.mkdir(parents=True, exist_ok=True)
        run(args.data.resolve(strict=True), args.arm, args.folder.resolve() / f"{args.arm}.json",
            args.manifest_sha256.lower(), qp_sha256=args.qp_sha256)
