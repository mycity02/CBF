"""Evaluate one arm on the frozen, trajectory-selected Waymo rear-approach set."""
import argparse
import json
import math
from pathlib import Path

from audit_waymo_rear_collisions import ContactAudit
from evaluate_waymo_holdout import ROOT
from summarize_native_dynamic_subset import digest, summarize


def run(data, method, output):
    import torch
    from eval_td3_policy import build_eval_env, load_td3_model
    from eval_td3_policy_rta import build_rta_plugin, evaluate

    if output.exists():
        raise FileExistsError(output)
    ref = ROOT / "analysis_outputs/waymo_action_guard_four_way_100.json"
    protocol = json.loads(ref.read_bytes())
    model_path = Path(protocol["checkpoint"])
    config = ROOT / "cfgs/rta_fsm_hocbf_geometric_guard.json"
    manifest = data / "selection_manifest.json"
    frozen = data / "selection_before_sim.json"
    m = json.loads(manifest.read_bytes())
    ids = [s["scenario_id"] for s in m["scenarios"]]
    if (m["cohort_type"] != "native_rear_approach" or m["sampling"]["uses_model_results"]
            or m["sampling"]["trajectory_edits"] or m["selected_overlap_with_training"]
            or m["selected_overlap_with_excluded_validation"] or len(ids) != 100 or len(set(ids)) != 100
            or digest(frozen) != m["verification"]["selection_before_sim_sha256"]
            or ids != [s["scenario_id"] for s in json.loads(frozen.read_bytes())["scenarios"]]
            or digest(config) != protocol["full_config_sha256"]
            or digest(model_path) != protocol["checkpoint_sha256"]):
        raise ValueError("Unverified cohort, checkpoint, or RTA configuration")
    files = [manifest, frozen, data / "dataset_summary.pkl", data / "dataset_mapping.pkl"]
    files.extend(data / row["file"] for row in m["scenarios"])
    sources = list((ROOT / "bmt/runtime_assurance").glob("*.py")) + [
        ROOT / name for name in ("eval_td3_policy.py", "eval_td3_policy_rta.py", "eval_rear_attack_timing.py",
                                 "scripts/audit_waymo_rear_collisions.py", "scripts/evaluate_waymo_holdout.py",
                                 "scripts/summarize_native_dynamic_subset.py", "scripts/evaluate_waymo_native_rear.py")]
    hashes = {p: digest(p) for p in files + sources + [model_path, config, ref]}
    expected = dict(protocol["environment_config"], data_directory=str(data))
    torch.set_num_threads(1)
    model = load_td3_model(model_path, "cpu")
    plugin = build_rta_plugin(method, str(config))
    env, n = build_eval_env(data, horizon=100, start_index=0, crash_vehicle_done=False)
    checked = ContactAudit(env, ids)
    try:
        actual = json.loads(json.dumps(env.config.get_dict(), default=repr))
        if n != len(ids) or actual != expected:
            raise ValueError(f"Protocol mismatch: {[k for k in actual if actual[k] != expected.get(k)]}")
        print(f"Starting {method}: {n} scenes, frozen manifest {hashes[manifest]}", flush=True)
        summary, episodes = evaluate(model, checked, n, 0, n, True, plugin)
    finally:
        checked.close()
    if checked.resets != ids or len(episodes) != n or len(checked.audits) != n:
        raise RuntimeError("Missing episodes or audits")
    for i, (episode, audit, scene) in enumerate(zip(episodes, checked.audits, m["scenarios"])):
        if not (episode["scenario_index"] == audit["scenario_index"] == scene["scenario_index"] == i
                and audit["scenario_id"] == ids[i] and math.isclose(
                    episode["reference_route_length"], scene["reference_route_length_m"], rel_tol=1e-6)):
            raise RuntimeError(f"Route mismatch at {i}")
        first = next((c for c in audit["physical_contacts"] if c["strict_rear"]), None)
        audit.update(confirmed_rear_collision=first is not None, first_rear_contact=first)
        episode.update(scenario_id=ids[i], contact_audit=audit)
    if any(digest(p) != h for p, h in hashes.items()):
        raise RuntimeError("Inputs changed during evaluation")
    metrics = summarize(episodes)
    rear = sum(e["contact_audit"]["confirmed_rear_collision"] for e in episodes)
    metrics.update(confirmed_rear_collision_count=rear, confirmed_rear_collision_rate=rear/n)
    result = dict(data_dir=str(data), selection_manifest=str(manifest), protocol_sha256=hashes[ref],
                  checkpoint=str(model_path), checkpoint_sha256=hashes[model_path],
                  input_file_sha256={p.name: hashes[p] for p in files},
                  source_file_sha256={p.relative_to(ROOT).as_posix(): hashes[p] for p in sources},
                  cohort_type=m["cohort_type"], eligible_as_unfiltered_validation=False,
                  device="cpu", deterministic=True, environment_config=actual, rta_enabled=plugin is not None,
                  full_config_sha256=hashes[config], method=method,
                  runtime_assurance=plugin.describe() if plugin else {"name": method},
                  metrics=metrics, summary=summary, episodes=episodes)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--method", choices=["none", "fsm_hocbf_qp"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data.resolve(strict=True), args.method, args.output.resolve())
