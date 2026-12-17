"""Freeze a natural rear-approach challenge set using recorded tracks only."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import pickle

from convert_waymo_validation_subset import (
    FRAME_CRC, index_shard, masked_crc32c, read_record, verify_simulation,
)


def rear_window(scenario):
    """Minimum worst-frame longitudinal TTC across continuous same-car windows."""
    ego = scenario.tracks[scenario.sdc_track_index].states
    best = None
    for j, track in enumerate(scenario.tracks):
        if j == scenario.sdc_track_index or track.object_type != 1:
            continue
        window = deque(maxlen=5)
        for k, (e, o) in enumerate(zip(ego, track.states)):
            if not e.valid or not o.valid:
                window.clear()
                continue
            x, y = math.cos(e.heading), math.sin(e.heading)
            dx, dy = e.center_x - o.center_x, e.center_y - o.center_y
            angle = o.heading - e.heading
            gap = dx*x + dy*y - (e.length + o.length*abs(math.cos(angle))
                                  + o.width*abs(math.sin(angle))) / 2
            closing = (o.velocity_x-e.velocity_x)*x + (o.velocity_y-e.velocity_y)*y
            if not (math.cos(angle) >= math.sqrt(0.5) and abs(dx*y-dy*x) <= (e.width+o.width)/2
                    and 0 < gap <= 30 and 1 <= closing < math.inf):
                window.clear()
                continue
            window.append((gap, closing))
            if len(window) == 5 and gap < window[0][0]:
                score = max(g / c for g, c in window)
                key = (score, k, track.id)
                if best is None or key < best[0]:
                    best = key, list(window)
    if best is None:
        return None
    (score, end, actor), samples = best
    return dict(rear_vehicle_track_id=actor, first_frame=end-4, last_frame=end,
                worst_ttc_s=score, gap_m=[g for g, _ in samples],
                closing_speed_mps=[c for _, c in samples])


def select(base, raw):
    from metadrive.scenario.utils import read_dataset_summary
    from scenarionet.converter.waymo.waymo_protos.scenario_pb2 import Scenario

    db = read_dataset_summary(base / "scenarionet_waymo_training_500")[0]
    train = {str(meta["scenario_id"]) for meta in db.values()}
    prior, exclusions = set(), []
    for suffix in ("20", "100", "100_replace15", "100_reward_sensitivity",
                   "100_reward_speed_guard", "100_shard00001_seed0"):
        path = base / ("scenarionet_waymo_validation_" + suffix) / "selection_manifest.json"
        content = path.read_bytes()
        ids = {entry["scenario_id"] for entry in json.loads(content)["scenarios"]}
        if len(ids) != int(suffix.split("_")[0]):
            raise ValueError(f"Incomplete prior selection: {path}")
        prior.update(ids)
        exclusions.append(dict(manifest=str(path), sha256=sha256(content).hexdigest(), scenarios=len(ids)))
    screen = base / "waymo_validation_screen_00001_00002_20261215.json"
    source = json.loads(screen.read_bytes())
    candidates = {row[1] for row in source["rows"]}
    if len(train) != 500 or len(candidates) != 213:
        raise ValueError("Unexpected training or prescreen snapshot")
    available = candidates - train - prior
    ranked, short, no_window, seen = [], [], [], set()
    for shard in source["sources"]:
        path = raw / shard["file"]
        index, digest = index_shard(path, Scenario)
        if digest != shard["sha256"] or seen.intersection(index):
            raise ValueError(f"Changed or overlapping source: {path}")
        seen.update(index)
        with path.open("rb") as stream:
            for sid in sorted(available.intersection(index)):
                ordinal, offset = index[sid]
                stream.seek(offset)
                s = Scenario.FromString(read_record(stream, path.stat().st_size)[1])
                states = s.tracks[s.sdc_track_index].states
                length = sum(math.hypot(b.center_x-a.center_x, b.center_y-a.center_y)
                             for a, b in zip(states, states[1:]) if a.valid and b.valid)
                if not math.isfinite(length) or length < 2.0 or not all(x.valid for x in states):
                    short.append(sid)
                    continue
                window = rear_window(s)
                if window is None:
                    no_window.append(sid)
                    continue
                ranked.append(dict(scenario_id=sid, source_shard=path.name, source_record_index=ordinal,
                                   offset=offset, recorded_route_length_m=length, **window))
    if not candidates <= seen:
        raise ValueError("Missing prescreened records")
    ranked.sort(key=lambda row: (row["worst_ttc_s"], row["scenario_id"]))
    print(f"Candidates {len(candidates)}, independent {len(available)}, short/invalid {len(short)}, "
          f"lost window {len(no_window)}, eligible {len(ranked)}", flush=True)
    return ranked, dict(
        source=dict(dataset="Waymo Open Motion Dataset", version="v1.2", split="validation",
                    shards=source["sources"], unique_records=len(seen)),
        prescreen_sha256=sha256(screen.read_bytes()).hexdigest(), prescreen_rules=source["screening"],
        training_scenarios_checked=len(train), excluded_validation_manifests=exclusions,
        prescreen_count=len(candidates), excluded_overlap=sorted(candidates-available),
        excluded_short_or_invalid=short, excluded_no_net_approach=no_window,
        selected_overlap_with_training=0, selected_overlap_with_excluded_validation=0,
        eligible_before_conversion=len(ranked),
    )


def export(base, raw, stage):
    from metadrive.scenario import ScenarioDescription as SD
    from metadrive.scenario.parse_object_state import get_idm_route, parse_full_trajectory
    from scenarionet.common_utils import save_summary_and_mapping
    from scenarionet.converter.waymo.utils import SPLIT_KEY, convert_waymo_scenario
    from scenarionet.converter.waymo.waymo_protos.scenario_pb2 import Scenario

    ranked, manifest = select(base, raw)
    stage.mkdir()
    entries, summary, mapping, rejected = [], {}, {}, []
    for rank, row in enumerate(ranked, start=1):
        sid = row["scenario_id"]
        path = raw / row["source_shard"]
        with path.open("rb") as stream:
            stream.seek(row.pop("offset"))
            _, payload, crc = read_record(stream, path.stat().st_size)
        s = Scenario.FromString(payload)
        if s.scenario_id != sid or FRAME_CRC.unpack(crc)[0] != masked_crc32c(payload):
            raise ValueError(f"Record integrity failure: {sid}")
        s.scenario_id += SPLIT_KEY + path.name
        scene = convert_waymo_scenario(s, version="v1.2")
        if scene[SD.ID] != sid:
            raise ValueError(f"Conversion changed ID: {sid}")
        length = float(get_idm_route(parse_full_trajectory(scene.get_sdc_track())).length)
        if not math.isfinite(length) or length < 2:
            rejected.append(sid)
            continue
        SD.update_summaries(scene)
        data = scene.to_dict()
        SD.sanity_check(data, check_self_type=True)
        name = SD.get_export_file_name("waymo", "v1.2", sid)
        with (stage / name).open("xb") as f:
            pickle.dump(data, f)
        summary[name], mapping[name] = scene[SD.METADATA], ""
        entries.append(dict(**row, risk_rank=rank, scenario_index=len(entries), file=name,
                            frames=scene[SD.LENGTH], reference_route_length_m=length))
        if len(entries) % 20 == 0:
            print("Exported", len(entries), flush=True)
        if len(entries) == 100:
            break
    if len(summary) != 100:
        raise ValueError("Fewer than 100 qualifying scenarios")
    save_summary_and_mapping(stage / SD.DATASET.SUMMARY_FILE,
                             stage / SD.DATASET.MAPPING_FILE, summary, mapping)
    manifest.update(
        cohort_type="native_rear_approach", eligible_as_unfiltered_validation=False,
        excluded_short_after_conversion=rejected, scenarios=entries,
        sampling=dict(count=len(entries), uses_route_length_or_model_results=True,
                      uses_route_length=True, uses_model_results=False, trajectory_edits=False,
                      rule="Require valid SDC track and recorded and MetaDrive path lengths >=2m. "
                           "Use all matching 5-frame same-vehicle windows from prescreen rules, not "
                           "just the earliest. Require net gap decrease. Rank scenes by the minimum "
                           "window maximum of gap/closing speed in seconds. Ties: first frame, "
                           "then track ID within scene; scene ID across scenes. Keep first 100."),
    )
    with (stage / "selection_before_sim.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, allow_nan=False)


def verify(stage, output, workers):
    from metadrive.scenario.utils import read_dataset_summary, read_scenario_data
    from metadrive.scenario import ScenarioDescription as SD

    path = stage / "selection_before_sim.json"
    manifest = json.loads(path.read_bytes())
    rows = manifest["scenarios"]
    ids = [e["scenario_id"] for e in rows]
    summary, files, mapping = read_dataset_summary(stage)
    if (len(set(ids)) != 100 or len(ids) != 100 or list(summary) != [e["file"] for e in rows]
            or [read_scenario_data(stage / mapping[name] / name)[SD.ID] for name in files] != ids):
        raise ValueError("Invalid saved dataset order or ID")
    if workers == 1:
        checks = verify_simulation(stage, ids)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(verify_simulation, stage, ids, range(i, len(ids), workers))
                     for i in range(workers)]
            checks = [row for task in tasks for row in task.result()]
    if sorted(x["scenario_index"] for x in checks) != list(range(100)):
        raise RuntimeError("Incomplete simulator checks")
    for check in checks:
        row = rows[check["scenario_index"]]
        if check["scenario_id"] != row["scenario_id"] or check["reference_route_length_m"] < 2:
            raise RuntimeError(f"Invalid simulator reference: {check}")
        row.update(check)
    manifest["verification"] = dict(scenarionet_readbacks_passed=len(files),
                                    metadrive_resets_passed=len(checks),
                                    metadrive_zero_action_steps_passed=len(checks),
                                    short_reference_routes_below_2_m=0,
                                    selection_before_sim_sha256=sha256(path.read_bytes()).hexdigest())
    with (stage / "selection_manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, allow_nan=False)
    stage.rename(output)
    print(output, manifest["verification"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory under Baseline Scenarios")
    parser.add_argument("--raw", type=Path, default=Path("E:/Waymo"))
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    parser.add_argument("--verify-staged", action="store_true")
    args = parser.parse_args()
    dest = args.output.resolve()
    temp = dest.with_name(dest.name + ".staging")
    if dest.exists() or (temp.exists() and not args.verify_staged):
        raise FileExistsError("Refusing to overwrite an existing dataset")
    if not args.verify_staged:
        export(dest.parent, args.raw, temp)
    verify(temp, dest, args.workers)
