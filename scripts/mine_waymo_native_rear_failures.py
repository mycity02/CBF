"""Discover baseline rear-contact failures without using RTA results or editing tracks."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import pickle

from audit_waymo_rear_collisions import ContactAudit
from convert_waymo_validation_subset import index_shard, read_record
from evaluate_waymo_holdout import ROOT
from summarize_native_dynamic_subset import digest


class FirstCrashAudit(ContactAudit):
    def reset(self, *, seed):
        result = super().reset(seed=seed)
        self.audit["first_crash_flag_step"] = None
        return result

    def step(self, action):
        result = super().step(action)
        if result[4].get("crash", False) and self.audit["first_crash_flag_step"] is None:
            self.audit["first_crash_flag_step"] = self.control_step
        return result


def save_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def export_batch(base, raw, shard, part, output):
    from metadrive.scenario import ScenarioDescription as SD
    from metadrive.scenario.parse_object_state import get_idm_route, parse_full_trajectory
    from metadrive.scenario.utils import read_dataset_summary, read_scenario_data
    from scenarionet.common_utils import save_summary_and_mapping
    from scenarionet.converter.waymo.utils import SPLIT_KEY, convert_waymo_scenario
    from scenarionet.converter.waymo.waymo_protos.scenario_pb2 import Scenario

    if output.exists():
        raise FileExistsError(output)
    source_path = base / "waymo_validation_screen_00001_00002_20261215.json"
    source = next(s for s in json.loads(source_path.read_bytes())["sources"] if s["shard_index"] == shard)
    previous = sorted(base.glob("scenarionet_waymo*/selection_manifest.json"))
    old_test = {s["scenario_id"] for p in previous for s in json.loads(p.read_bytes())["scenarios"]}
    training_path = base / "scenarionet_waymo_training_500"
    training = {str(m["scenario_id"]) for m in read_dataset_summary(training_path)[0].values()}
    if len(training) != 500 or len(old_test) != 335:
        raise ValueError(f"Unexpected exclusions: {len(training)} training, {len(old_test)} prior validation")
    data = raw / source["file"]
    index, data_hash = index_shard(data, Scenario)
    if data_hash != source["sha256"] or len(index) != source["records"]:
        raise ValueError("The source does not match the previously recorded shard")

    entries, short, overlaps = [], [], []
    summary, mapping = {}, {}
    raw_count = 0
    output.mkdir(parents=True, exist_ok=False)
    with data.open("rb") as stream:
        file_size = data.stat().st_size
        for sid, (ordinal, offset) in index.items():
            if ordinal % 2 != part:
                continue
            raw_count += 1
            if sid in old_test or sid in training:
                overlaps.append(sid)
                continue
            stream.seek(offset)
            # The whole-shard SHA-256 is pinned above; read_record also checks framing.
            scenario = Scenario.FromString(read_record(stream, file_size)[1])
            if scenario.scenario_id != sid:
                raise ValueError(f"Index mismatch: {sid}")
            states = scenario.tracks[scenario.sdc_track_index].states
            length = sum(math.hypot(b.center_x - a.center_x, b.center_y - a.center_y)
                         for a, b in zip(states, states[1:]) if a.valid and b.valid)
            if not math.isfinite(length) or length < 2 or not all(x.valid for x in states):
                short.append({"scenario_id": sid, "reason": "raw_path_short_or_invalid"})
                continue
            scenario.scenario_id += SPLIT_KEY + data.name
            converted = convert_waymo_scenario(scenario, version="v1.2")
            if converted[SD.ID] != sid:
                raise ValueError(f"Conversion changed ID: {sid}")
            reference_length = float(get_idm_route(parse_full_trajectory(converted.get_sdc_track())).length)
            if not math.isfinite(reference_length) or reference_length < 2:
                short.append({"scenario_id": sid, "reason": "reference_path_short_or_invalid"})
                continue
            SD.update_summaries(converted)
            scene = converted.to_dict()
            SD.sanity_check(scene, check_self_type=True)
            name = SD.get_export_file_name("waymo", "v1.2", sid)
            with (output / name).open("xb") as file:
                pickle.dump(scene, file)
            summary[name], mapping[name] = converted[SD.METADATA], ""
            entries.append(dict(scenario_id=sid, shard=shard, record=ordinal, file=name,
                                reference_route_length_m=reference_length))
            if len(entries) % 20 == 0:
                print(f"Converted {len(entries)} scenes", flush=True)
    save_summary_and_mapping(output / SD.DATASET.SUMMARY_FILE, output / SD.DATASET.MAPPING_FILE, summary, mapping)
    _, names, saved_mapping = read_dataset_summary(output)
    if [read_scenario_data(output / saved_mapping[n] / n)[SD.ID] for n in names] != [
            scene["scenario_id"] for scene in entries]:
        raise ValueError("Saved ScenarioNet order mismatch")
    if raw_count != len(entries) + len(short) + len(overlaps) or digest(data) != data_hash:
        raise ValueError("Source changed or counts do not reconcile")
    manifest = dict(source=str(data), source_sha256=data_hash, shard=shard, part=part,
                    raw_count=raw_count, prior_overlap=overlaps, short_or_invalid=short,
                    excluded_manifests={str(p): digest(p) for p in previous},
                    training_summary_sha256=digest(training_path / SD.DATASET.SUMMARY_FILE),
                    scenarios=entries)
    save_json(output / "candidate_manifest.json", manifest)
    return manifest


def mine(output, manifest):
    import torch
    from eval_td3_policy import build_eval_env, load_td3_model
    from eval_td3_policy_rta import evaluate

    ref = ROOT / "analysis_outputs/waymo_action_guard_four_way_100.json"
    prior = json.loads(ref.read_bytes())
    checkpoint = Path(prior["checkpoint"])
    if digest(checkpoint) != prior["checkpoint_sha256"]:
        raise ValueError("Baseline checkpoint changed")
    paths = [output / row["file"] for row in manifest["scenarios"]]
    paths += [output / n for n in ("candidate_manifest.json", "dataset_summary.pkl", "dataset_mapping.pkl")]
    paths += [checkpoint, ref, Path(__file__).resolve(), ROOT / "eval_td3_policy.py",
              ROOT / "eval_td3_policy_rta.py", ROOT / "scripts/audit_waymo_rear_collisions.py"]
    hashes = {p: digest(p) for p in paths}
    ids = [e["scenario_id"] for e in manifest["scenarios"]]
    torch.set_num_threads(1)
    model = load_td3_model(checkpoint, "cpu")
    env, count = build_eval_env(output, horizon=100, start_index=0, crash_vehicle_done=False)
    checked = FirstCrashAudit(env, ids)
    try:
        expected = dict(prior["environment_config"], data_directory=str(output), num_scenarios=len(ids))
        actual = json.loads(json.dumps(env.config.get_dict(), default=repr))
        if count != len(ids) or actual != expected:
            raise ValueError(f"Environment differs from baseline: {[k for k in actual if actual[k] != expected.get(k)]}")
        print(f"Scanning {count} previously unused eligible cases with TD3, RTA off", flush=True)
        _, episodes = evaluate(model, checked, count, 0, count, True, None)
    finally:
        checked.close()
    if checked.resets != ids or len(episodes) != count or len(checked.audits) != count:
        raise ValueError("Incomplete audit")
    classes = Counter()
    for row, e, audit in zip(manifest["scenarios"], episodes, checked.audits):
        if (audit["scenario_id"] != row["scenario_id"] or audit["scenario_index"] != e["scenario_index"]
                or not math.isclose(row["reference_route_length_m"], e["reference_route_length"], rel_tol=1e-6)):
            raise ValueError(f"Audit scene mismatch: {row}")
        contacts = audit["physical_contacts"]
        first_rear = next((h for h in contacts if h["strict_rear"]), None)
        flag = audit["first_crash_flag_step"]
        if first_rear is None:
            label = "no_confirmed_rear"
        elif not contacts[0]["strict_rear"] or (flag is not None and flag < first_rear["step"]):
            label = "rear_after_other_or_unlocalized_collision"
        elif first_rear["step"] == 1:
            label = "rear_on_first_step"
        else:
            label = "rear_first_collision"
        classes[label] += 1
        audit.update(first_rear_contact=first_rear, confirmed_rear_collision=first_rear is not None)
        e.update(scenario_id=row["scenario_id"], contact_audit=audit, discovery_label=label)
    if any(digest(p) != expected for p, expected in hashes.items()):
        raise RuntimeError("Evidence files changed during the rollout")
    save_json(output / "baseline_audit.json", dict(
        protocol_sha256=hashes[ref], checkpoint_sha256=hashes[checkpoint], environment_config=actual,
        input_sha256={str(p): value for p, value in hashes.items()}, rta_enabled=False, deterministic=True,
        eligible_count=count, counts=dict(classes), episodes=episodes,
    ))
    print(json.dumps(dict(scanned=count, **classes)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--raw", type=Path, default=Path("E:/Waymo"))
    parser.add_argument("--shard", type=int, choices=(1, 2), required=True)
    parser.add_argument("--part", type=int, choices=(0, 1), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    manifest = export_batch(args.base.resolve(strict=True), args.raw.resolve(strict=True),
                            args.shard, args.part, output)
    mine(output, manifest)


if __name__ == "__main__":
    main()
