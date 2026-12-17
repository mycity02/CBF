"""Paired comparison of the frozen full RTA replays and the no-FSM arm.

The archive supplies the scenario list, not the outcomes used for selection.
Use the optimized serial control replays, not the old parallel solver runs.
The new arm's concurrent execution times are not comparable.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from evaluate_waymo_native_holdout_batch import NO_FSM, ROOT, contact_events, digest, save_new, summarize

FULL = "fsm_hocbf_qp"
DEFAULT_ARCHIVE = ROOT / "analysis_outputs/waymo_native_holdout500/summary.json"
DEFAULT_OUTPUT = ROOT / "analysis_outputs/waymo_native_holdout500_no_fsm"


def require(test, message):
    if not test:
        raise ValueError(message)


def flags(e):
    return dict(
        rear=e["events"]["rear"], front=e["events"]["front"], side=e["events"]["side"],
        front_or_side=e["events"]["front_or_side"], collision=e["collision"],
        out=e["out_of_road"], arrive=e["arrive_dest"],
        clean=e["arrive_dest"] and not e["collision"] and not e["out_of_road"],
    )


def metrics(episodes):
    m = summarize(episodes)
    m.update({k: sum(flags(e)[k] for e in episodes) for k in flags(episodes[0])})
    m["steps"] = sum(e["episode_length"] for e in episodes)
    m["infeasible_steps"] = sum(e["rta_infeasible_steps"] for e in episodes)
    m["transitions"] = sum(e["rta_fsm_transitions"] for e in episodes)
    for k in ("rta_mode_counts", "rta_action_guard_counts", "rta_fallback_counts"):
        counts = Counter()
        for e in episodes:
            counts.update(e[k])
        m[k] = dict(counts)
    return m


def paired(rows):
    result = {}
    for ev in rows[0][FULL]:
        counts = dict(no_fsm_only=0, full_only=0, both=0, neither=0)
        for r in rows:
            a, b = r[NO_FSM][ev], r[FULL][ev]
            name = ("both" if b else "no_fsm_only") if a else ("full_only" if b else "neither")
            counts[name] += 1
        a, b = counts["no_fsm_only"], counts["full_only"]
        counts["p_exact_two_sided"] = min(
            1., 2 * sum(math.comb(a+b, i) for i in range(min(a, b)+1)) / 2**(a+b))
        result[ev] = counts
    return result

def verify_runs(base, full, index):
    require((base["method"], full["method"]) == (NO_FSM, FULL), "Unexpected arms")
    for key in ("manifest_sha256", "metadrive", "environment_config", "device", "deterministic"):
        require(base[key] == full[key], f"Batch {index}: {key} changed")
    require(base["runtime_assurance"]["config"] == full["runtime_assurance"]["config"],
            f"Batch {index}: controller configurations differ")
    # Only the dispatch script and the new stateless adapter may differ.
    def common(d):
        unique = {"fsm_ablation.py", "evaluate_waymo_native_holdout_batch.py"}
        return {p: v for p, v in d["input_hashes"].items() if Path(p).name not in unique}
    require(common(base) == common(full), f"Batch {index}: incompatible inputs")
    for f in ("bmt/runtime_assurance/fsm_ablation.py", "scripts/evaluate_waymo_native_holdout_batch.py"):
        path = ROOT / f
        require(base["input_hashes"][str(path)] == digest(path), f"Source changed: {f}")


def analyze(archive_path, output):
    archive = json.loads(archive_path.read_bytes())
    require(archive["n"] == 500 and archive["non_timing_differences"] == 0, "Unexpected archive")
    require([b["batch"] for b in archive["batches"]] == [1,2,3,4,5], "Expected five batches")
    episodes = {NO_FSM: [], FULL: []}
    rows, batches = [], []
    for batch in archive["batches"]:
        i = batch["batch"]
        source = ROOT / batch["serial_report"]
        require(digest(source) == batch["report_sha256"], f"Full replay changed: {i}")
        local = output / f"batch{i:02d}" / (NO_FSM + ".json")
        full, base = (json.loads(p.read_bytes()) for p in (source, local))
        verify_runs(base, full, i)
        manifest = Path(batch["manifest"])
        require(digest(manifest) == batch["manifest_sha256"] == base["manifest_sha256"],
                f"Batch {i}: manifest changed")
        scenes = json.loads(manifest.read_bytes())["scenarios"]
        require(len(scenes) == 100, "Expected 100 scenes")
        for j, (row, a, b) in enumerate(zip(scenes, base["episodes"], full["episodes"], strict=True)):
            for e in (a, b):
                require(e["scenario_index"] == j and e["scenario_id"] == row["scenario_id"]
                        and e["control_step_seconds"] == 0.1
                        and e["events"] == contact_events(e["contact_audit"])
                        and sum(e["rta_action_guard_counts"].values()) == e["episode_length"],
                        f"Bad pairing or missing action guard at {i}:{j}")
            require(a["rta_fsm_transitions"] == 0 and
                    a["rta_mode_counts"] == {"nominal": a["episode_length"]},
                    f"FSM still active at {i}:{j}")
            rows.append({"batch":i, "index":j, "scenario_id":row["scenario_id"],
                         NO_FSM:flags(a), FULL:flags(b)})
        for run in (base, full):
            episodes[run["method"]].extend(run["episodes"])
        batches.append(dict(batch=i, manifest_sha256=batch["manifest_sha256"],
                            full_sha256=digest(source), no_fsm_sha256=digest(local),
                            metrics={k:metrics(v[-100:]) for k,v in episodes.items()},
                            paired=paired(rows[-100:])))
    require(len({r["scenario_id"] for r in rows}) == 500, "Duplicate scenarios")
    totals = {k:metrics(v) for k,v in episodes.items()}
    for key in flags(episodes[FULL][0]):
        require(totals[FULL][key] == archive["metrics"][FULL][key], f"Archive mismatch: {key}")
    results = dict(n=len(rows), archive_sha256=digest(archive_path), timing_comparison_valid=False,
                   metrics=totals, paired=paired(rows), batches=batches)
    save_new(output / "paired_summary.json", dict(**results, scenes=rows))
    print(json.dumps({"metrics":totals, "paired":results["paired"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    analyze(args.archive, args.output)
