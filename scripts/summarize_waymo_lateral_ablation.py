"""Verify the two targeted ablations and build per-scene paired summaries."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from evaluate_waymo_lateral_ablation import ARMS, OUTPUT, read
from evaluate_waymo_native_holdout_batch import NO_FSM, ROOT, contact_events, digest, save_new
from summarize_waymo_fsm_ablation import DEFAULT_ARCHIVE, DEFAULT_OUTPUT, FULL, flags, metrics, require


LONGITUDINAL, NO_ESCAPE = ARMS
PAIRS = ((LONGITUDINAL, NO_FSM), (NO_ESCAPE, FULL))


def compare(rows, a, b):
    result = {}
    for ev in rows[0][a]:
        groups = Counter((r[a][ev], r[b][ev]) for r in rows)
        left, right = groups[True, False], groups[False, True]
        p = min(1., 2 * sum(math.comb(left+right, j) for j in range(min(left, right)+1)) / 2**(left+right))
        result[ev] = dict(left_only=left, right_only=right, both=groups[True, True],
                          neither=groups[False, False], exact_mcnemar_p=p)
    changed_rear = [
        dict(batch=r["batch"], index=r["index"], scenario_id=r["scenario_id"], left=r[a], right=r[b])
        for r in rows if r[a]["rear"] != r[b]["rear"]
    ]
    return dict(left=a, right=b, outcomes=result, changed_rear=changed_rear,
                avoided_rear_by_right=sum(not r["right"]["rear"] for r in changed_rear),
                avoided_rear_and_clean_by_right=sum(
                    not r["right"]["rear"] and r["right"]["clean"] for r in changed_rear),
                avoided_rear_with_other_collision_by_right=sum(
                    not r["right"]["rear"] and r["right"]["collision"] for r in changed_rear))


def summarize(folder, through):
    old = read(DEFAULT_ARCHIVE)
    frozen = read(DEFAULT_OUTPUT / "paired_summary.json")
    require(digest(DEFAULT_ARCHIVE) == frozen["archive_sha256"] and old["n"] == 500, "Invalid archive")
    rows, batches = [], []
    cohorts = {key: [] for key in (LONGITUDINAL, NO_FSM, NO_ESCAPE, FULL)}
    for b, archived in zip(old["batches"][:through], frozen["batches"][:through], strict=True):
        i = b["batch"]
        files = {FULL: ROOT / b["serial_report"],
                 NO_FSM: DEFAULT_OUTPUT / f"batch{i:02d}" / f"{NO_FSM}.json",
                 **{arm: folder / f"batch{i:02d}" / f"{arm}.json" for arm in ARMS}}
        hashes = {arm: digest(path) for arm, path in files.items()}
        require(hashes[NO_FSM] == archived["no_fsm_sha256"] and
                hashes[FULL] == b["report_sha256"] == archived["full_sha256"], "Invalid reference reports")
        runs = {arm: read(path) for arm, path in files.items()}
        config = runs[FULL]["runtime_assurance"]["config"]
        ref = runs[NO_FSM]
        for arm, run in runs.items():
            require(run["method"] == arm and run["runtime_assurance"]["config"] == config,
                    f"Arm or configuration changed in batch {i}: {arm}")
            for key in ("manifest_sha256", "environment_config", "metadrive", "device", "deterministic"):
                require(run[key] == ref[key], f"Protocol mismatch: {i}/{arm}/{key}")
            if arm in ARMS:
                require(run["ablation"]["no_fsm_sha256"] == hashes[NO_FSM] and run["ablation"]["batch"] == i,
                        "Ablation ran against a different reference")
                live = (Path(__file__).with_name("evaluate_waymo_lateral_ablation.py"),
                        ROOT / "bmt/runtime_assurance/lateral_ablation.py",
                        ROOT / "bmt/runtime_assurance/fsm_ablation.py")
                require(run["ablation"]["source_sha256"] == {p.name: digest(p) for p in live},
                        "Ablation code differs between evaluation and summarization")
        batch_rows = []
        manifest = Path(b["manifest"])
        require(digest(manifest) == b["manifest_sha256"] == ref["manifest_sha256"], "Manifest changed")
        indexes = read(manifest)["scenarios"]
        arms = list(runs)
        for j, (scene, *episodes) in enumerate(zip(indexes, *(runs[k]["episodes"] for k in arms), strict=True)):
            sid = scene["scenario_id"]
            obs = dict(zip(arms, episodes))
            for key, ep in obs.items():
                require(ep["scenario_index"] == j and ep["scenario_id"] == sid and
                        ep["events"] == contact_events(ep["contact_audit"]) and
                        ep["control_step_seconds"] == .1 and
                        sum(ep["rta_action_guard_counts"].values()) == ep["episode_length"],
                        f"Outcome or telemetry invalid: {i}/{j}/{key}")
                cohorts[key].append(ep)
            batch_rows.append(dict(batch=i, index=j, scenario_id=sid,
                                   **{a: flags(e) for a, e in obs.items()}))
        require(len(batch_rows) == 100, "Unexpected number of scenes")
        rows.extend(batch_rows)
        batches.append(dict(batch=i, sha256=hashes, manifest_sha256=b["manifest_sha256"],
                            metrics={a: metrics(d["episodes"]) for a, d in runs.items()},
                            pairs=[compare(batch_rows, a, b) for a, b in PAIRS]))
    require(len({r["scenario_id"] for r in rows}) == len(rows) == through*100, "Overlap in selected scenes")
    applied = {}
    for arm, k in ((LONGITUDINAL, "curvature_locked"), (NO_ESCAPE, "had_escape_reference_removed")):
        counts = [e["ablation_steps"][k] for e in cohorts[arm]]
        if arm == NO_ESCAPE:
            for ep, n in zip(cohorts[arm], counts):
                require(n == sum(ep["rta_mode_counts"].get(m, 0) for m in ("escape_left", "escape_right")),
                        "Missing escape ablation telemetry")
        require(sum(counts) > 0, f"The ablation {arm} never activated")
        applied[arm] = dict(steps=sum(counts), scenes=sum(n > 0 for n in counts))
    totals = {arm: metrics(episodes) for arm, episodes in cohorts.items()}
    pairs = [compare(rows, a, b) for a, b in PAIRS]
    if through == 5:
        for arm in (FULL, NO_FSM):
            for key in flags(cohorts[arm][0]):
                require(totals[arm][key] == frozen["metrics"][arm][key], "Frozen outcome mismatch")
    name = "paired_summary.json" if through == 5 else f"paired_summary_through{through:02d}.json"
    save_new(folder / name, dict(n=len(rows), timing_comparison_valid=False, metrics=totals,
                                 applied=applied, pairs=pairs, batches=batches, scenes=rows))
    print("arm rear front side collision out arrive clean speed")
    for arm, m in totals.items():
        print(arm, *(m[k] for k in ("rear", "front", "side", "collision", "out", "arrive", "clean")),
              round(m["average_speed_mps"], 3))
    for p in pairs:
        print(p["left"], "vs", p["right"], p["outcomes"]["rear"])
    print("Activations:", applied)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    parser.add_argument("--through", type=int, default=5, choices=range(1, 6))
    args = parser.parse_args()
    summarize(args.folder, args.through)
