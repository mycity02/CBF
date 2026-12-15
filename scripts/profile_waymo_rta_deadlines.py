"""Profile selected frozen Waymo scenes without changing the controller."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import wraps
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

from audit_waymo_rear_collisions import ContactAudit
from evaluate_waymo_native_holdout_batch import FULL, REFERENCE, ROOT, digest, save_new


SERIAL = ROOT / "analysis_outputs/waymo_native_holdout400_serial_deadlines"
METHOD = "fsm_hocbf_qp"


def scene_arg(value):
    try:
        batch, index = map(int, value.split(":"))
        if not 1 <= batch <= 4 or not 0 <= index < 100:
            raise ValueError
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected batch:index (1–4, 0–99)") from exc
    return batch, index


class Profiler:
    def __init__(self):
        self.steps = []
        self.active = None
        self.call_counts = None

    def new_record(self):
        self.active = defaultdict(lambda: [0, 0, 0])
        self.call_counts = Counter()

    def timed(self, key, func, by_caller=False):
        @wraps(func)
        def wrapped(*args, **kwargs):
            if self.active is None:
                return func(*args, **kwargs)
            label = key
            if by_caller:
                caller = sys._getframe(1)
                label = f"{key}:{caller.f_code.co_name}:{caller.f_lineno}"
            start_cpu = time.thread_time_ns()
            start_wall = time.perf_counter_ns()
            try:
                return func(*args, **kwargs)
            finally:
                wall = time.perf_counter_ns() - start_wall
                cpu = time.thread_time_ns() - start_cpu
                stat = self.active[label]
                stat[0] += 1
                stat[1] += wall
                stat[2] += cpu
                if by_caller and "constraints" in kwargs:
                    self.call_counts[f"{label}:max_rows"] = max(
                        self.call_counts[f"{label}:max_rows"], len(kwargs["constraints"])
                    )
        return wrapped

    def action(self, original):
        timed = self.timed("filter_total", original)

        @wraps(original)
        def filter_action(env, action):
            self.new_record()
            try:
                safe, telemetry = timed(env, action)
                self.steps.append(dict(
                    step=len(self.steps) + 1,
                    mode=telemetry["rta_mode"],
                    fallback=telemetry["rta_fallback_mode"],
                    hard_feasible=telemetry["rta_hard_feasible"],
                    guard=telemetry.get("rta_action_guard_status"),
                    outer_qp_solves=telemetry["rta_qp_solve_count"],
                    obstacles=telemetry["rta_obstacle_count"],
                    stages={name: dict(calls=n, wall_ms=wall/1e6, thread_cpu_ms=cpu/1e6)
                            for name, (n, wall, cpu) in self.active.items()},
                    constraint_counts=dict(self.call_counts),
                ))
                return safe, telemetry
            finally:
                self.active = None
        return filter_action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=scene_arg, action="append", required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qp-sha256", help="Pin a candidate qp.py instead of the archived solver")
    args = parser.parse_args()
    if args.repeat < 1 or args.output.exists():
        parser.error("use a positive repeat count and a new output")

    import torch
    from bmt.runtime_assurance import fsm, qp
    from bmt.runtime_assurance.metadrive_plugin import MetaDriveCBFPlugin
    from eval_td3_policy import build_eval_env, load_td3_model
    from eval_td3_policy_rta import build_rta_plugin, evaluate

    protocol = json.loads(REFERENCE.read_bytes())
    archive = json.loads((SERIAL / "summary.json").read_bytes())
    reference = json.loads((ROOT / "analysis_outputs/waymo_native_holdout400_summary.json").read_bytes())
    checkpoint = Path(protocol["checkpoint"])
    for file, expected in [(checkpoint, protocol["checkpoint_sha256"]), (FULL, protocol["full_config_sha256"])]:
        if digest(file) != expected:
            raise ValueError(f"Experiment input has changed: {file}")
    for rel, expected in protocol["source_file_sha256"].items():
        if args.qp_sha256 and Path(rel).as_posix() == "bmt/runtime_assurance/qp.py":
            expected = args.qp_sha256.lower()
        if digest(ROOT / rel) != expected:
            raise ValueError(f"Experiment source has changed: {rel}")
    torch.set_num_threads(1)
    model = load_td3_model(checkpoint, "cpu")
    profiler = Profiler()
    groups = defaultdict(list)
    for batch, index in args.scene:
        groups[batch].append(index)
    reports = []
    # The archived run entered each scene after reusing the environment for all
    # prior episodes. Targeted runs may differ; record rather than hide that.
    class TargetAudit(ContactAudit):
        def reset(self, *, seed):
            self.resets = list(self.ids[:seed])
            return super().reset(seed=seed)

    with ExitStack() as stack:
        def instrument(obj, attr, key, by_caller=False):
            stack.enter_context(patch.object(obj, attr, profiler.timed(key, getattr(obj, attr), by_caller)))

        for obj, attr, key in (
            (MetaDriveCBFPlugin, "_vehicle_objects", "list_actors"),
            (MetaDriveCBFPlugin, "_vehicle_state", "actor_state"),
            (MetaDriveCBFPlugin, "_road_geometry", "road_geometry"),
            (MetaDriveCBFPlugin, "_remember_velocities", "remember_velocities"),
            (fsm.FSMHOCBF, "filter", "fsm_filter"),
            (fsm.FSMHOCBF, "_current_active_obstacles", "active_obstacles"),
            (fsm.FSMHOCBF, "_assess_threats", "threats"),
            (fsm.FSMHOCBF, "_build_barriers", "barriers"),
            (fsm.FSMHOCBF, "_guard_action", "guard"),
            (fsm.FSMHOCBF, "_road_recovery_reference", "road_recovery"),
            (fsm.SafetySupervisorFSM, "update", "supervisor"),
            (fsm, "solve_prioritized_projection", "prioritized_qp"),
            (qp, "_penalty_fallback", "penalty_fallback"),
            (qp, "_minimize_maximum_violation", "minimax_fallback"),
        ):
            instrument(obj, attr, key)
        instrument(fsm, "solve_weighted_projection", "direct_projection", by_caller=True)
        instrument(qp, "solve_weighted_projection", "inner_projection", by_caller=True)
        if hasattr(qp, "_Projection2D"):
            instrument(qp._Projection2D, "project", "prepared_projection", by_caller=True)

        for batch, indices in groups.items():
            row = reference["batch_reports"][batch - 1]
            manifest = Path(row["manifest"])
            calibration = archive["batches"][batch - 1]
            trace_path = SERIAL / calibration["trace"]
            if digest(manifest) != row["manifest_sha256"] or digest(trace_path) != calibration["trace_sha256"]:
                raise ValueError("Manifest or original timing trace has changed")
            selected = json.loads(manifest.read_bytes())["scenarios"]
            traces = json.loads(trace_path.read_bytes())["episodes"]
            prior = json.loads((SERIAL / calibration["report"]).read_bytes())
            env, n = build_eval_env(manifest.parent, protocol["environment_config"]["horizon"],
                                    crash_vehicle_done=False)
            checked = TargetAudit(env, tuple(s["scenario_id"] for s in selected))
            try:
                config = json.loads(json.dumps(env.config.get_dict(), default=repr))
                if config != prior["environment_config"]:
                    raise ValueError("Profile environment differs from the original run")
                plugin = build_rta_plugin(METHOD, str(FULL))
                with patch.object(plugin, "filter_action", profiler.action(plugin.filter_action)):
                    for repetition in range(1, args.repeat + 1):
                        for index in indices:
                            profiler.steps = []
                            _, episodes = evaluate(model, checked, 1, index, n, True, plugin)
                            actual = env.engine.data_manager.current_scenario_id
                            scene_id = selected[index]["scenario_id"]
                            if actual != scene_id or traces[index]["scenario_id"] != scene_id:
                                raise ValueError("Unexpected scene in replay")
                            serial = prior["episodes"][index]
                            profile = episodes[0]
                            checks = ("episode_length", "rta_fallback_counts", "rta_mode_counts",
                                      "rta_qp_solves", "rta_infeasible_steps", "arrive_dest",
                                      "out_of_road", "collision", "route_completion")
                            differing = [key for key in checks if serial[key] != profile[key]]
                            old_latency = traces[index]["samples_ms"]
                            reports.append(dict(batch=batch, index=index, scenario_id=scene_id,
                                                repetition=repetition, steps=profiler.steps,
                                                differences_vs_serial=differing,
                                                replay_outcome={key: profile[key] for key in checks},
                                                archived_deadline_misses=sum(ms > 100 for ms in old_latency)))
                            print(f"Profiled batch {batch} scene {index} repeat {repetition}; "
                                  f"differences vs archive: {differing}", flush=True)
            finally:
                checked.close()
    save_new(args.output, dict(method=METHOD, timer="perf_counter_ns and thread_time_ns",
                              qp_sha256=digest(ROOT / "bmt/runtime_assurance/qp.py"),
                              stage_times_are_inclusive=True, execution_mode="targeted resets",
                              scenes=reports))


if __name__ == "__main__":
    main()
