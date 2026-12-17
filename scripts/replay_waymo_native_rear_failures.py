"""Reproduce the selected TD3 failures, then replay with the frozen RTA configuration."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from evaluate_waymo_holdout import ROOT
from mine_waymo_native_rear_failures import FirstCrashAudit, save_json
from summarize_native_dynamic_subset import digest, summarize


class RoadAudit(FirstCrashAudit):
    def reset(self, *, seed):
        # The discovery audit expects consecutive indices starting from zero.
        # Use the original seed without requiring earlier episodes to be run.
        observation, info = self.env.reset(seed=seed)
        actual_id = self.env.engine.data_manager.current_scenario_id
        if actual_id != self.ids[seed]:
            raise RuntimeError(f"Scenario index or ID mismatch: {seed} read {actual_id}")
        self.resets.append(seed)
        self.ego = self.env.agent
        self.ego_node = self.ego.chassis.node()
        self.audit = dict(scenario_index=seed, scenario_id=actual_id, physical_contacts=[],
                          native_vehicle_collision_steps=[], native_vehicle_steps_without_contact=[],
                          first_crash_flag_step=None, first_out_of_road_step=None)
        if self.native_physics is None:
            from panda3d.core import PythonCallbackObject
            from metadrive.engine.core.collision_callback import collision_callback

            self.native_collision_callback = collision_callback
            self.native_physics = self.env.engine.step_physics_world
            self.world = self.env.engine.physics_world.dynamic_world
            self.callback = PythonCallbackObject(self._contact_callback)
            self.world.setContactAddedCallback(self.callback)
            self.env.engine.step_physics_world = self._physics
        return observation, info

    def step(self, action):
        result = super().step(action)
        if result[4].get("out_of_road", False) and self.audit["first_out_of_road_step"] is None:
            self.audit["first_out_of_road_step"] = self.control_step
        return result


def study(catalog, output, full_prefix=False):
    import torch
    from eval_td3_policy import build_eval_env, load_td3_model
    from eval_td3_policy_rta import build_rta_plugin, evaluate

    if output.exists():
        raise FileExistsError(output)
    selection = json.loads(catalog.read_bytes())
    if selection["cohort_type"] != "baseline_failure_diagnostic" or selection["used_rta_outcomes"]:
        raise ValueError("Selection must be based on TD3-only failures")
    cases = [e for e in selection["cases"] if e["case_type"] == "rear_first_collision"]
    if len(cases) != 10 or len({c["scenario_id"] for c in cases}) != 10:
        raise ValueError("Expected the ten unique frozen first-impact rear cases")
    buckets = defaultdict(list)
    for case in cases:
        buckets[Path(case["data_directory"]).resolve(strict=True)].append(case)
    protocol = ROOT / "analysis_outputs/waymo_action_guard_four_way_100.json"
    recorded_settings = json.loads(protocol.read_bytes())
    model_path = Path(recorded_settings["checkpoint"])
    config = ROOT / "cfgs/rta_fsm_hocbf_geometric_guard.json"
    hashes = {p: digest(p) for p in [
        catalog, protocol, model_path, config, Path(__file__), ROOT / "eval_td3_policy_rta.py",
        *sorted((ROOT / "bmt/runtime_assurance").glob("*.py")),
    ]}
    if (hashes[model_path] != recorded_settings["checkpoint_sha256"]
            or hashes[config] != recorded_settings["full_config_sha256"]):
        raise ValueError("Model or full RTA configuration differs from the frozen version")
    audited = {}
    for batch in selection["batches"]:
        parent = Path(batch["directory"])
        manifest, audit = (parent / name for name in ("candidate_manifest.json", "baseline_audit.json"))
        hashes.update({manifest: batch["candidate_manifest_sha256"], audit: batch["baseline_audit_sha256"]})
        original = json.loads(audit.read_bytes())
        if (original["rta_enabled"] or original["checkpoint_sha256"] != hashes[model_path]
                or original["protocol_sha256"] != hashes[protocol]):
            raise ValueError(f"Mismatched source audit: {parent}")
        for path, expected in original["input_sha256"].items():
            p = Path(path)
            if p in hashes and hashes[p] != expected:
                raise ValueError(f"Conflicting frozen hash: {p}")
            hashes[p] = expected
        audited[parent] = original

    def verify_hashes():
        for path, value in hashes.items():
            if digest(path) != value:
                raise ValueError(f"Input changed: {path}")

    verify_hashes()
    torch.set_num_threads(1)
    model = load_td3_model(model_path, "cpu")

    def arm(method):
        results = {}
        for directory, entries in buckets.items():
            baseline = audited[directory]
            ids = [e["scenario_id"] for e in baseline["episodes"]]
            indices = [e["scenario_index"] for e in entries]
            env_config = baseline["environment_config"]
            env, count = build_eval_env(directory, horizon=env_config["horizon"],
                                       crash_vehicle_done=env_config["crash_vehicle_done"])
            audit = RoadAudit(env, ids)
            try:
                if env_config != json.loads(json.dumps(env.config.get_dict(), default=repr)) or count != len(ids):
                    raise ValueError(f"Baseline settings changed: {directory}")
                plugin = build_rta_plugin(method, str(config))
                print(f"{method}: {directory.name} index {indices}", flush=True)
                rollouts = [(0, max(indices) + 1)] if full_prefix else [(i, 1) for i in indices]
                observed = {}
                for index, n in rollouts:
                    _, episodes = evaluate(model, audit, n, index, count, True, plugin)
                    traces = audit.audits[-n:]
                    if (len(traces) != n or len(episodes) != n or audit.resets[-n:] != list(range(index, index+n))
                            or [trace["scenario_id"] for trace in traces] != ids[index:index+n]):
                        raise ValueError("Incomplete or mismatched replay")
                    observed.update({e["scenario_index"]: (e, a) for e, a in zip(episodes, traces)})
                for c in entries:
                    i, sid = c["scenario_index"], c["scenario_id"]
                    e, a = observed[i]
                    ref = baseline["episodes"][i]
                    if (sid != ids[i] or sid != a["scenario_id"] or i != a["scenario_index"]
                            or not math.isclose(e["reference_route_length"], ref["reference_route_length"], rel_tol=1e-6)
                            or e["control_step_seconds"] != ref["control_step_seconds"]):
                        raise ValueError(f"Scenario route or timing drift: {sid}")
                    hit = next((h for h in a["physical_contacts"] if h["strict_rear"]), None)
                    a.update(first_rear_contact=hit, confirmed_rear_collision=hit is not None)
                    e.update(scenario_id=sid, contact_audit=a)
                    if plugin is None:
                        first = c["first_rear_contact"]
                        e["discovery_exact_rear_match"] = (
                            hit is not None and all(hit[k] == first[k] for k in ("step", "vehicle_id"))
                        )
                        e["discovery_first_collision_reproduced"] = (
                            hit is not None and hit["step"] > 1
                            and a["first_crash_flag_step"] == hit["step"]
                            and a["physical_contacts"][0] == hit
                            and not any(not h["strict_rear"] and h["step"] == hit["step"]
                                        and h["physics_substep"] == hit["physics_substep"]
                                        for h in a["physical_contacts"])
                        )
                        e["discovery_replay_delta"] = {
                            k: (e[k] - ref[k]) for k in ("episode_length", "reward", "avg_speed_mps")
                        }
                        e["discovery_replay_outcome_preserved"] = all(
                            e[k] == ref[k] for k in ("collision", "arrive_dest", "out_of_road")
                        )
                    results[sid] = e
            finally:
                audit.close()
        return results

    off = arm("none")
    reproduced = sum(e["discovery_first_collision_reproduced"] for e in off.values())
    exact = sum(e["discovery_exact_rear_match"] for e in off.values())
    print(f"TD3 replay: {reproduced}/10 reproduced as first collision; {exact}/10 exact step and vehicle. "
          "Starting full RTA.", flush=True)
    on = arm("fsm_hocbf_qp")
    paired = []
    for case in cases:
        sid = case["scenario_id"]
        a, b = off[sid], on[sid]
        original_step = case["first_rear_contact"]["step"]
        replay_hit = a["contact_audit"]["first_rear_contact"]
        trigger_step = max(original_step, replay_hit["step"]) if replay_hit else original_step
        audit = b["contact_audit"]
        rear = audit["confirmed_rear_collision"]
        crash = b["collision"] or bool(audit["physical_contacts"])
        road = b["out_of_road"] or audit["first_out_of_road_step"] is not None
        reached = b["episode_length"] >= trigger_step
        if not a["discovery_first_collision_reproduced"]:
            outcome = "baseline_first_collision_not_reproduced"
        elif rear:
            outcome = "rear_contact"
        elif crash or road:
            outcome = "other_collision_or_road_departure"
        elif not reached:
            outcome = "clean_arrival_before_reference" if b["arrive_dest"] else "ended_before_reference"
        else:
            outcome = "clean_arrival" if b["arrive_dest"] else "clean_through_reference_no_arrival"
        paired.append(dict(case=case, baseline=a, rta=b, outcome=outcome, reached_reference_step=reached,
                           reference_step=trigger_step,
                           rta_ever_collision=crash, rta_ever_out_of_road=road))
    verify_hashes()
    result = dict(
        cohort_type="baseline_failure_diagnostic", eligible_as_unfiltered_validation=False,
        full_prefix=full_prefix, cases_reproduced=reproduced, exact_step_vehicle_reproduced=exact,
        decision_rule="No rear contact, no other collision or road departure, and exposure at least through "
                      "the later of the discovery and replay rear-contact steps; distinguish arrival and timeout.",
        manifest_sha256=hashes[catalog], checkpoint_sha256=hashes[model_path], full_config_sha256=hashes[config],
        baseline_metrics=summarize(off.values()), rta_metrics=summarize(on.values()),
        outcome_counts=dict(Counter(p["outcome"] for p in paired)), paired=paired,
    )
    save_json(output, result)
    print(json.dumps(result["outcome_counts"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full-prefix", action="store_true",
                        help="Reproduce every prior reset in each original batch")
    args = parser.parse_args()
    study(args.catalog.resolve(strict=True), args.output.resolve(), args.full_prefix)
