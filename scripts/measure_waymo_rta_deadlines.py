"""Re-run the frozen full-RTA arm serially and retain its original wall-clock samples."""

import argparse
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from evaluate_waymo_native_holdout_batch import ROOT, digest, run, save_new


METHOD = "fsm_hocbf_qp"
DEADLINE_MS = 100.0
REFERENCE = ROOT / "analysis_outputs/waymo_native_holdout400_summary.json"
VERIFY_FIELDS = ("scenario_id", "episode_length", "events", "collision",
                 "out_of_road", "arrive_dest", "rta_qp_solves",
                 "rta_infeasible_steps", "rta_fallback_counts", "rta_mode_counts",
                 "rta_action_guard_counts", "route_completion", "reward", "avg_speed_mps")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--qp-sha256", help="Pin a candidate qp.py instead of the archived solver")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    reference = json.loads(REFERENCE.read_bytes())
    batches = reference["batch_reports"]
    if reference["n"] != 400 or [r["batch"] for r in batches] != [1, 2, 3, 4]:
        raise ValueError("Expected the four frozen batches")
    output.mkdir(parents=True, exist_ok=False)

    from bmt.runtime_assurance.metrics import latency_stats
    import numpy as np
    import eval_td3_policy_rta as evaluator

    def capture(samples, deadline_ms):
        # This hook runs after the episode, outside the timed filter call.
        if not np.isclose(deadline_ms, DEADLINE_MS):
            raise ValueError(f"Unexpected control period: {deadline_ms} ms")
        captured.append(list(samples))
        return latency_stats(samples, deadline_ms)

    def report(samples):
        stats = latency_stats(samples, DEADLINE_MS)
        stats["rta_deadline_misses"] = sum(ms > DEADLINE_MS for ms in samples)
        return stats

    started = datetime.now(timezone.utc).isoformat()
    all_samples = []
    all_ids = set()
    batch_results = []
    late_steps = []
    slowest_steps = []
    for row in batches:
        batch = row["batch"]
        manifest = Path(row["manifest"])
        prior_pair = ROOT / row["paired_report"]
        if digest(prior_pair) != row["paired_sha256"]:
            raise ValueError(f"Archived batch report changed: {prior_pair}")
        prior = prior_pair.parent / f"{METHOD}.json"
        prior_sha = json.loads(prior_pair.read_bytes())["per_arm_report_sha256"][METHOD]
        if digest(prior) != prior_sha:
            raise ValueError(f"Archived arm changed: {prior}")
        prior_run = json.loads(prior.read_bytes())

        captured = []
        print(f"Starting serial batch {batch}/4", flush=True)
        target = output / f"batch{batch:02d}_full.json"
        with patch.object(evaluator, "latency_stats", capture):
            run(manifest.parent, METHOD, target, row["manifest_sha256"], qp_sha256=args.qp_sha256)
        current = json.loads(target.read_bytes())
        episodes = current["episodes"]
        episode_samples = captured[:-1]
        pooled = [ms for trace in episode_samples for ms in trace]
        if (len(captured) != 101 or len(episodes) != 100 or pooled != captured[-1]
                or len(pooled) != current["metrics"]["evaluated_control_steps"]
                or any(not np.isfinite(ms) or ms < 0 for ms in pooled)):
            raise ValueError(f"Inconsistent timing trace for batch {batch}")

        differences = [
            dict(scenario_id=ep["scenario_id"], fields=fields)
            for old, ep in zip(prior_run["episodes"], episodes, strict=True)
            if (fields := [key for key in VERIFY_FIELDS if old.get(key) != ep.get(key)])
        ]
        traces = []
        for episode, trace in zip(episodes, episode_samples, strict=True):
            scene_id = episode["scenario_id"]
            if scene_id in all_ids or len(trace) != episode["episode_length"]:
                raise ValueError(f"Duplicate scene or wrong trace length: {scene_id}")
            all_ids.add(scene_id)
            index = episode["scenario_index"]
            traces.append(dict(scenario_index=index, scenario_id=scene_id, samples_ms=trace))
            for step, ms in enumerate(trace, start=1):
                if ms > DEADLINE_MS:
                    late_steps.append(dict(batch=batch, scenario_index=index,
                                           scenario_id=scene_id, step=step, latency_ms=ms))
            ms = max(trace)
            slowest_steps.append(dict(batch=batch, scenario_index=index, scenario_id=scene_id,
                                      step=trace.index(ms) + 1, latency_ms=ms))
        trace_file = output / f"batch{batch:02d}_latency_trace.json"
        save_new(trace_file, dict(batch=batch, deadline_ms=DEADLINE_MS, episodes=traces))
        all_samples.extend(pooled)
        current_stats = report(pooled)
        baseline = prior_run["summary"]
        batch_results.append(dict(
            batch=batch, metrics=current_metrics(current["metrics"]), serial=current_stats,
            parallel={key: baseline[key] for key in current_stats if key in baseline},
            parallel_deadline_misses=round(baseline["rta_deadline_miss_rate"] * baseline["rta_filter_calls"]),
            differences_vs_parallel=differences, report=target.name, trace=trace_file.name,
            manifest_sha256=row["manifest_sha256"], trace_sha256=digest(trace_file),
        ))
        print(f"Finished batch {batch}/4: {json.dumps(current_stats)}", flush=True)

    previous_n = sum(r["parallel"]["rta_filter_calls"] for r in batch_results)
    previous_late = sum(r["parallel_deadline_misses"] for r in batch_results)
    if len(all_ids) != 400 or len(late_steps) != report(all_samples)["rta_deadline_misses"]:
        raise ValueError("Inconsistent pooled count")
    result = dict(
        method=METHOD, scenes=len(all_ids), condition="one CPU evaluation process; batches sequential",
        measurement="wall-clock filter_action; excludes TD3 inference, environment step/render, reset/load",
        started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
        python=sys.version.split()[0], operating_system=platform.platform(),
        cpu_identifier=os.environ.get("PROCESSOR_IDENTIFIER"), logical_cpus=os.cpu_count(),
        torch_threads=1, archive_sha256=digest(REFERENCE), serial=report(all_samples),
        qp_sha256=digest(ROOT / "bmt/runtime_assurance/qp.py"),
        parallel_reference=dict(rta_filter_calls=previous_n, rta_deadline_misses=previous_late,
                                rta_deadline_miss_rate=previous_late / previous_n),
        batches=batch_results, late_steps=late_steps,
        slowest_scenes=sorted(slowest_steps, key=lambda rec: rec["latency_ms"], reverse=True)[:20],
    )
    save_new(output / "summary.json", result)
    print(f"Serial result: {json.dumps(result['serial'])}", flush=True)


def current_metrics(metrics):
    return {key: metrics[key] for key in ("count", "rear_scenes", "collisions", "road_events",
                                          "clean_arrivals", "evaluated_control_steps")}


if __name__ == "__main__":
    main()
