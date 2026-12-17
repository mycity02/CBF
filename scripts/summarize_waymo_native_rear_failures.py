"""Freeze the IDs located in a no-RTA discovery scan, retaining exact replay indices."""

import argparse
from collections import Counter
import json
from pathlib import Path

from summarize_native_dynamic_subset import digest


def summarize(base, folder):
    prescreen = base / "waymo_validation_screen_00001_00002_20261215.json"
    prescreened = {r[1] for r in json.loads(prescreen.read_bytes())["rows"]}
    batches, cases = [], []
    all_ids, source_positions = set(), set()
    totals = Counter()
    for shard in (1, 2):
        for part in (0, 1):
            batch = folder / f"shard_{shard}_part_{part}"
            manifest = batch / "candidate_manifest.json"
            audit = batch / "baseline_audit.json"
            m, r = (json.loads(p.read_bytes()) for p in (manifest, audit))
            if (r["rta_enabled"] or not r["deterministic"] or m["shard"] != shard or m["part"] != part
                    or r["input_sha256"][str(manifest)] != digest(manifest)):
                raise ValueError(f"Not a frozen TD3-only scan: {batch}")
            ids = [e["scenario_id"] for e in m["scenarios"]]
            if (len(ids) != len(set(ids)) or all_ids.intersection(ids)
                    or ids != [e["scenario_id"] for e in r["episodes"]]):
                raise ValueError(f"Mismatched or repeated scenario IDs: {batch}")
            all_ids.update(ids)
            by_batch = Counter()
            for i, (entry, ep) in enumerate(zip(m["scenarios"], r["episodes"])):
                sid = entry["scenario_id"]
                if (ep["scenario_index"] != i or entry["record"] % 2 != part
                        or (shard, entry["record"]) in source_positions):
                    raise ValueError(f"Lost exact replay index for {sid}")
                source_positions.add((shard, entry["record"]))
                by_batch["scanned"] += 1
                if sid in prescreened:
                    by_batch["screened_scanned"] += 1
                evidence = ep["contact_audit"]["first_rear_contact"]
                if evidence is None:
                    continue
                by_batch["any_rear"] += 1
                label = ep["discovery_label"]
                if label == "rear_first_collision":
                    nonrear_at_same_instant = any(
                        not h["strict_rear"] and h["step"] == evidence["step"]
                        and h["physics_substep"] == evidence["physics_substep"]
                        for h in ep["contact_audit"]["physical_contacts"]
                    )
                    if nonrear_at_same_instant:
                        label = "rear_and_other_at_same_substep"
                by_batch[label] += 1
                if sid in prescreened:
                    by_batch["screened_rear"] += 1
                    if label == "rear_first_collision":
                        by_batch["screened_rear_first_collision"] += 1
                cases.append(dict(scenario_id=sid, case_type=label, data_directory=str(batch),
                                  shard=shard, source_record_index=entry["record"], scenario_index=i,
                                  scene_file=entry["file"], first_rear_contact=evidence,
                                  baseline_first_crash_step=ep["contact_audit"]["first_crash_flag_step"],
                                  baseline_first_vehicle_contact=ep["contact_audit"]["physical_contacts"][0],
                                  baseline_end_step=ep["episode_length"], baseline_out_of_road=ep["out_of_road"],
                                  baseline_arrive=ep["arrive_dest"], baseline_termination=ep["termination_reason"],
                                  in_recorded_approach_prescreen=sid in prescreened))
            by_batch.update(raw=m["raw_count"], prior_overlap=len(m["prior_overlap"]),
                            short_or_invalid=len(m["short_or_invalid"]))
            totals.update(by_batch)
            batches.append(dict(shard=shard, part=part, directory=str(batch), counts=dict(by_batch),
                                candidate_manifest_sha256=digest(manifest), baseline_audit_sha256=digest(audit),
                                checkpoint_sha256=r["checkpoint_sha256"], protocol_sha256=r["protocol_sha256"]))
    if (totals["raw"] != 576 or totals["raw"] != totals["prior_overlap"] + totals["short_or_invalid"] + totals["scanned"]
            or totals["any_rear"] != len(cases) or len({x["checkpoint_sha256"] for x in batches}) != 1
            or len({x["protocol_sha256"] for x in batches}) != 1):
        raise ValueError("Scan totals or inputs do not reconcile")
    return dict(
        cohort_type="baseline_failure_diagnostic",
        eligible_as_unfiltered_validation=False,
        trajectory_edits=False,
        selected_using_no_rta_results=True,
        used_rta_outcomes=False,
        replay_note="Keep the original batch directory and scenario index to preserve the reset seed.",
        primary_subset="rear_first_collision: earliest audited vehicle contact is strict rear, "
                       "no earlier crash flag, no nonrear contact at the same physics substep, and contact after step 1.",
        counts=dict(totals), batches=batches, cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    root = args.folder.resolve(strict=True)
    data = summarize(args.base.resolve(strict=True), root)
    with (root / "diagnostic_cases.json").open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(data["counts"]))
