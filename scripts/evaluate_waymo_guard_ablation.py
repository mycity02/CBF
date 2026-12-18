"""Toggle only the final non-rear action guard on the frozen 500-scene cohort."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import evaluate_waymo_native_holdout_batch as evaluation
from bmt.runtime_assurance.adaptive_plugin import FSMHOCBFPlugin
from bmt.runtime_assurance.types import CBFConfig
from evaluate_waymo_lateral_ablation import OUTPUT as LATERAL_OUTPUT, read
from summarize_waymo_fsm_ablation import DEFAULT_ARCHIVE, FULL, flags, metrics, require
from summarize_waymo_lateral_ablation import compare


ARM = "fsm_hocbf_qp_no_action_guard"
FLAG = "fsm_nonrear_action_guard"
OUTPUT = evaluation.ROOT / "analysis_outputs/waymo_native_holdout500_action_guard_ablation_v1"
SCRIPT = Path(__file__).resolve()
# Original runner before the reporting-only fix for omitted guard counters.
V1_RUNNER_SHA256 = "fd60353a359cccad2b17631c76b69604337a7c2d41c5196059af01d746b58d1d"


class UnguardedPlugin(FSMHOCBFPlugin):
    name = ARM

    def __init__(self, cfg):
        require(cfg.fsm_nonrear_action_guard and not cfg.fsm_prioritize_nonrear_safety,
                "Expected frozen guard profile, not the strict-tier controller")
        super().__init__(replace(cfg, fsm_nonrear_action_guard=False))


def full_report(batch):
    source = evaluation.ROOT / batch["serial_report"]
    require(evaluation.digest(source) == batch["report_sha256"], "Archived full replay changed")
    return read(source)


def protocol(on, off):
    require((on["method"], off["method"]) == (FULL, ARM), "Unexpected arms")
    for key in ("manifest_sha256", "environment_config", "metadrive", "device", "deterministic"):
        require(on[key] == off[key], f"Protocol differs: {key}")
    c_on, c_off = (r["runtime_assurance"]["config"] for r in (on, off))
    require(c_on[FLAG] is True and c_off == {**c_on, FLAG: False}, "Other controller settings changed")
    for r in (on, off):
        require(r["runtime_assurance"]["name"] == r["method"], "Unexpected dispatched plugin")
    # The archived dispatch script predates the no-FSM arm. It is checked by
    # the original runner for frozen model, env, simulator inputs and QP code.
    def hashes(r):
        return {k: h for k, h in r["input_hashes"].items()
                if Path(k).name != "evaluate_waymo_native_holdout_batch.py"}
    require(hashes(on) == hashes(off), "Model, sources, or scene bytes differ")


def run(number, folder):
    import eval_td3_policy_rta

    source_sha = evaluation.digest(SCRIPT)
    archive = read(DEFAULT_ARCHIVE)
    batch = archive["batches"][number - 1]
    require(batch["batch"] == number and archive["n"] == 500, "Wrong campaign")
    full = full_report(batch)
    original_save = evaluation.save_new

    def build(name, config_path, **kwargs):
        require(name == ARM, "Unexpected ablation dispatch")
        return UnguardedPlugin(CBFConfig.from_mapping(read(Path(config_path))))

    def save(path, report):
        protocol(full, report)
        require(evaluation.digest(SCRIPT) == source_sha, "Ablation harness changed during evaluation")
        report["ablation"] = dict(batch=number, full_sha256=batch["report_sha256"],
                                 source_sha256=source_sha, timing_comparison_valid=False)
        original_save(path, report)

    path = folder / f"batch{number:02d}" / f"{ARM}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = Path(batch["manifest"]).parent
    with patch.object(eval_td3_policy_rta, "build_rta_plugin", build), patch.object(evaluation, "save_new", save):
        evaluation.run(data, ARM, path, batch["manifest_sha256"], qp_sha256=archive["serial_qp_sha256"])


def contact_step(ep, kind):
    first = {}
    for hit in ep["contact_audit"]["physical_contacts"]:
        if kind == "rear" and hit["strict_rear"]:
            return hit["step"]
        first.setdefault(hit["vehicle_id"], hit)
    if kind == "front_or_side":
        return next((h["step"] for h in first.values()
                     if h["ego_contact_longitudinal_m"] > -.35*h["ego_length_m"]), None)
    return None


def summarize(folder):
    old = read(DEFAULT_ARCHIVE)
    lateral_path = LATERAL_OUTPUT / "paired_summary.json"
    lateral = read(lateral_path)
    cohorts = {ARM: [], FULL: []}
    rows, batches = [], []
    source_ids = set()
    current_sha = evaluation.digest(SCRIPT)
    for batch, previous in zip(old["batches"], lateral["batches"], strict=True):
        i = batch["batch"]
        path = folder / f"batch{i:02d}" / f"{ARM}.json"
        on, off = full_report(batch), read(path)
        protocol(on, off)
        manifest = Path(batch["manifest"])
        require(evaluation.digest(manifest) == batch["manifest_sha256"] == on["manifest_sha256"],
                f"Scene list changed at {i}")
        require(batch["report_sha256"] == previous["sha256"][FULL] == off["ablation"]["full_sha256"]
                and i == off["ablation"]["batch"]
                and off["ablation"]["source_sha256"] in (current_sha, V1_RUNNER_SHA256),
                "The primary comparison does not match the frozen/lateral campaign")
        source_ids.add(off["ablation"]["source_sha256"])
        batch_rows = []
        for j, (scene, a, b) in enumerate(zip(read(manifest)["scenarios"], off["episodes"], on["episodes"], strict=True)):
            sid = scene["scenario_id"]
            for e in (a, b):
                require(e["scenario_index"] == j and e["scenario_id"] == sid and
                        e["events"] == evaluation.contact_events(e["contact_audit"]) and
                        e["control_step_seconds"] == .1, f"Episode audit mismatch at {i}:{j}")
            require(not a.get("rta_action_guard_counts") and
                    sum(b["rta_action_guard_counts"].values()) == b["episode_length"],
                    f"The guard did not toggle cleanly at {i}:{j}")
            batch_rows.append(dict(
                batch=i, index=j, scenario_id=sid, **{ARM: flags(a), FULL: flags(b)},
                full_action_guard=b["rta_action_guard_counts"],
                full_relaxed_rear_steps=b["rta_fallback_counts"].get("action_guard+relaxed_rear", 0),
                contacts={arm: {event: contact_step(e, event) for event in ("front_or_side", "rear")}
                          for arm, e in ((ARM, a), (FULL, b))},
            ))
            cohorts[ARM].append(a)
            cohorts[FULL].append(b)
        require(len(batch_rows) == 100, "Wrong batch size")
        rows.extend(batch_rows)
        batches.append(dict(batch=i, off_sha256=evaluation.digest(path), full_sha256=batch["report_sha256"],
                            outcomes=compare(batch_rows, ARM, FULL)["outcomes"]))
    require(len({r["scenario_id"] for r in rows}) == len(rows) == lateral["n"] == old["n"] == 500
            and all(tuple(r[k] for k in ("batch", "index", "scenario_id", FULL))
                    == tuple(p[k] for k in ("batch", "index", "scenario_id", FULL))
                    for r, p in zip(rows, lateral["scenes"], strict=True)), "Cohorts differ")
    require(len(source_ids) == 1, "The five batches used different runners")
    # The frozen evaluator omits this field entirely when the guard is off.
    totals = {arm: metrics([dict(e, rta_action_guard_counts=e.get("rta_action_guard_counts", {}))
                            for e in eps]) for arm, eps in cohorts.items()}
    pairs = compare(rows, ARM, FULL)
    for ev in ("front_or_side", "rear", "collision", "out", "clean"):
        pairs[f"changes_{ev}"] = [r for r in rows if r[ARM][ev] != r[FULL][ev]]
    previous_pairs = old["pairs_vs_full"]["fsm_hocbf_qp_no_rear"]
    combined = dict(
        n=len(rows), metrics={**lateral["metrics"], **totals}, pairs=[*lateral["pairs"], pairs],
        original_rear_protection=dict(
            off=old["metrics"]["fsm_hocbf_qp_no_rear"], on=old["metrics"][FULL],
            pair=previous_pairs),
        timing_comparison_valid=False, batches=batches, guard_runner_sha256=source_ids.pop(),
        lateral_sha256=evaluation.digest(lateral_path), original_archive_sha256=evaluation.digest(DEFAULT_ARCHIVE),
    )
    evaluation.save_new(folder / "paired_summary.json", dict(**combined, scenes=rows))
    print("arm rear front side front_or_side collision out arrive clean speed")
    for name, m in totals.items():
        print(name, *(m[k] for k in ("rear", "front", "side", "front_or_side", "collision", "out", "arrive", "clean")),
              round(m["average_speed_mps"], 3))
    for key in ("front_or_side", "rear", "collision", "out", "clean"):
        print(key, pairs["outcomes"][key])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    op = parser.add_mutually_exclusive_group(required=True)
    op.add_argument("--batch", type=int, choices=range(1, 6))
    op.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.folder)
    else:
        run(args.batch, args.folder)
