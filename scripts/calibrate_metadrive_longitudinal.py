"""Calibrate the MetaDrive longitudinal interface without changing any RTA arm.

Collect on whole scenes from batches 1/3/5, fit once, then blindly validate
command tracking on disjoint scenes from batches 2/4. The reported plant and
tolerances are for this simulation setup, not estimates of real-car limits.
"""

import argparse
import json
import logging
import random
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate_waymo_native_holdout_batch import FULL, REFERENCE, digest, save_new


CAMPAIGN = ROOT / "analysis_outputs/waymo_native_holdout500/summary.json"
FIT_BATCHES, VERIFY_BATCHES = (1, 3, 5), (2, 4)
FIT_SPEEDS = (2.5, 7.0, 13.0)
VERIFY_SPEEDS = (1.5, 4.5, 10.0, 15.5)
FIT_ACCELS = (-6.0, -4.5, -3.0, -1.5, -0.7, 0.0, 0.7, 1.8, 3.0)
VERIFY_ACCELS = (-6.0, -4.8, -2.2, -0.6, 0.0, 1.2, 2.6, 3.0)
STOP_SPEEDS = (0.2, 0.55)
LIMITS = (-6.0, 3.0)
ERROR_GATE = {"mae": 0.25, "p95_abs_error": 0.50, "max_abs_error": 1.0}
WARM_STEPS = 4


def read(path):
    return json.loads(Path(path).read_bytes())


def scene_plan(batch, selected):
    # Preregistered draw: route length only, no policy or collision outcomes.
    eligible = [row for row in selected if row["reference_route_length_m"] >= 35.0]
    count = 2 if batch in FIT_BATCHES else 3
    return sorted(random.Random(20261218 + batch).sample(eligible, count),
                  key=lambda row: row["scenario_index"])


def native_gains(plant):
    mass = plant["body_mass"]
    physics_step = plant["physics_step_seconds"]
    return (4.0 * plant["max_engine_force"] / mass,
            4.0 * plant["max_brake_force"] / (mass * physics_step))


def accel_to_pedal(target, speed, plant, multipliers):
    """Return (pedal, effective target, clipping reason), for calibration only."""
    drive, brake = np.asarray(native_gains(plant)) * np.asarray(multipliers)
    lower = max(LIMITS[0], -speed / plant["control_step_seconds"], -brake)
    upper = min(LIMITS[1], drive)
    effective = float(np.clip(target, lower, upper))
    reason = None if target == effective else ("stopping" if target < lower else "drive_limit")
    # At exact zero pedal, the engine deliberately applies its coasting brake.
    pedal = effective / (drive if effective >= 0.0 else brake)
    return float(pedal), effective, reason


def planar_velocity(ego):
    return np.asarray(ego.velocity, dtype=float)[:2].copy()


def forward(ego):
    h = np.asarray(ego.heading, dtype=float)[:2].copy()
    return h / np.linalg.norm(h)


def reset_to_speed(env, scene, target_speed):
    env.reset(seed=scene["scenario_index"])
    if env.engine.data_manager.current_scenario_id != scene["scenario_id"]:
        raise RuntimeError("Scene ID does not match the frozen manifest")
    env.agent.set_velocity(target_speed * forward(env.agent))
    for _ in range(WARM_STEPS):
        _, _, terminated, truncated, info = env.step([0.0, 0.0])
        if terminated or truncated or invalid_state(info):
            return False
    env.agent.set_velocity(target_speed * forward(env.agent))
    return True


def invalid_state(info):
    return any(info.get(k, False) for k in (
        "crash", "crash_vehicle", "crash_object", "crash_human",
        "crash_building", "crash_sidewalk", "out_of_road",
    ))


def collect(batch, coeff_file, output):
    import torch
    from eval_td3_policy import build_eval_env
    from bmt.runtime_assurance.metrics import control_step_seconds

    fit = batch in FIT_BATCHES
    if fit != (coeff_file is None):
        raise ValueError("Pass frozen coefficients for validation batches only")
    coefficients = (1.0, 1.0) if fit else read(coeff_file)["multipliers"]
    config = read(FULL)
    protocol = read(REFERENCE)
    if tuple(config[k] for k in ("min_acceleration", "max_acceleration")) != LIMITS:
        raise ValueError("Diagnostic acceleration limits differ from the reference")
    source = read(CAMPAIGN)["batches"][batch - 1]
    manifest = Path(source["manifest"])
    if digest(manifest) != source["manifest_sha256"]:
        raise ValueError("Scenario manifest changed")
    selected = read(manifest)["scenarios"]
    seed_plan = scene_plan(batch, selected)
    torch.set_num_threads(1)
    env, count = build_eval_env(manifest.parent, protocol["environment_config"]["horizon"],
                                crash_vehicle_done=False)
    expected = read(ROOT / source["serial_report"])["environment_config"]
    if count != len(selected) or json.loads(json.dumps(env.config.get_dict(), default=repr)) != expected:
        raise RuntimeError("Diagnostic and archived environments differ")
    dt = control_step_seconds(env)
    physics_dt = float(env.config["physics_world_step_size"])
    valid, invalid = [], []
    hists = {}
    try:
        for scene in seed_plan:
            env.reset(seed=scene["scenario_index"])
            ego = env.agent
            plant = ego.get_dynamics_parameters()
            plant.update(body_mass=float(ego.chassis.node().getMass()),
                         vehicle_class=type(ego).__name__,
                         physics_step_seconds=physics_dt, control_step_seconds=dt,
                         enable_reverse=bool(ego.enable_reverse))
            if plant["enable_reverse"] or abs(plant["body_mass"] - plant["mass"]) > 0.01:
                raise ValueError("Expected the original non-reversing vehicle and matching mass")
            hists[scene["scenario_id"]] = plant
            common = {"batch": batch, "index": scene["scenario_index"],
                      "scenario_id": scene["scenario_id"]}

            def sample(initial_speed, test_accels, kind, steering=0.0):
                if not reset_to_speed(env, scene, initial_speed):
                    invalid.append(dict(common, kind=kind, initial_speed=initial_speed,
                                        targets=list(test_accels), reason="warmup contact/termination"))
                    return
                for target in test_accels:
                    heading = forward(env.agent)
                    v0 = float(planar_velocity(env.agent) @ heading)
                    p, effective, limit = accel_to_pedal(target, max(v0, 0.0), plant, coefficients)
                    _, _, terminated, truncated, info = env.step([steering, p])
                    endpoint = float(planar_velocity(env.agent) @ heading)
                    result = dict(common, kind=kind, initial_speed=initial_speed,
                                  requested_accel=target, effective_target=effective, clipping=limit,
                                  pedal=p, steering=steering, before_speed=v0, after_speed=endpoint,
                                  measured_accel=(endpoint-v0) / dt)
                    if invalid_state(info) or terminated or truncated:
                        invalid.append(dict(result, reason="measurement contact/termination"))
                        break
                    valid.append(result)

            speeds = FIT_SPEEDS if fit else VERIFY_SPEEDS
            accels = FIT_ACCELS if fit else VERIFY_ACCELS
            for s in speeds:
                for a in accels:
                    sample(s, (a,), "steady")
            if not fit:
                for s in STOP_SPEEDS:
                    for a in (-6.0, -2.2, 0.0, 1.2):
                        sample(s, (a,), "near_stop")
                for angle in (-0.12, 0.0, 0.12):
                    sample(7.5, (1.2, 2.6, -4.8, -6.0, -2.2, 0.0, 1.2),
                           "command_sequence", angle)
            print(f"B{batch} i{scene['scenario_index']} {scene['scenario_id']}: "
                  f"{len(valid)} valid, {len(invalid)} flagged (running totals)", flush=True)
    finally:
        env.close()
    save_new(output, dict(stage="fit" if fit else "verify", batch=batch,
        script_sha256=digest(__file__), metadrive_version=version("metadrive-simulator"),
        numpy_version=np.__version__, manifest=str(manifest), manifest_sha256=digest(manifest),
        chosen_scenes=seed_plan, dt=dt, physics_dt=physics_dt, limits=LIMITS, plant=hists,
        coefficients_sha256=digest(coeff_file) if coeff_file else None,
        multipliers_used=coefficients, records=valid, excluded_records=invalid))


def load_batches(paths, stage, expected):
    runs = [read(p) for p in paths]
    if sorted(run["batch"] for run in runs) != list(expected):
        raise ValueError(f"Need exactly the planned {stage} batches {expected}")
    if any(run["stage"] != stage or run["script_sha256"] != digest(__file__) for run in runs):
        raise ValueError("Reports are not from the same script and stage")
    return runs


def fit(paths, output):
    runs = load_batches(paths, "fit", FIT_BATCHES)
    per_scene = {}
    for run in runs:
        for ident, plant in run["plant"].items():
            rows = [r for r in run["records"] if r["scenario_id"] == ident]
            drive, brake = native_gains(plant)
            # Give each distinct vehicle/scene one vote per sign.
            factors = [np.median([r["measured_accel"]/(g*r["pedal"]) for r in rows
                                  if sign*r["pedal"] > 0.0])
                       for sign,g in ((1,drive),(-1,brake))]
            if not np.all(np.isfinite(factors)):
                raise ValueError(f"Missing either drive or brake measurements in {ident}")
            per_scene[ident] = np.asarray(factors).tolist()
    multipliers = np.median(list(per_scene.values()), axis=0).tolist()
    save_new(output, dict(model="two signed gains from vehicle parameters, fitted scale per sign",
        scale_order=["drive", "brake"], multipliers=multipliers, physical_command_limits=LIMITS,
        per_scene=per_scene, train_reports_sha256={p.name:digest(p) for p in paths},
        script_sha256=digest(__file__), validation_batches=VERIFY_BATCHES))
    print(f"Fitted drive/brake multipliers: {multipliers}", flush=True)


def error_summary(rows, *, old_model=False):
    if not rows:
        return None
    target = [(6.0 if r["pedal"] < 0.0 else 3.0) * r["pedal"]
              if old_model else r["effective_target"] for r in rows]
    errors = np.asarray([r["measured_accel"] for r in rows])-target
    return dict(n=len(rows), bias=float(errors.mean()), mae=float(np.abs(errors).mean()),
                p95_abs_error=float(np.quantile(np.abs(errors), .95)),
                max_abs_error=float(np.abs(errors).max()))


def summarize(paths, coeff_file, output):
    coeff = read(coeff_file)
    runs = load_batches(paths, "verify", VERIFY_BATCHES)
    if any(run["coefficients_sha256"] != digest(coeff_file) for run in runs):
        raise ValueError("Validation did not use exactly the frozen calibration")
    ids = {ident for run in runs for ident in run["plant"]}
    if ids.intersection(coeff["per_scene"]):
        raise ValueError("Fitting and validation overlap")
    rows = [r for run in runs for r in run["records"]]
    steady = [r for r in rows if r["kind"]=="steady"]
    per_kind = {kind:error_summary([r for r in rows if r["kind"]==kind])
                for kind in ("steady", "near_stop", "command_sequence")}
    by_request = {}
    for a in VERIFY_ACCELS:
        group = [r for r in steady if r["requested_accel"]==a]
        total = error_summary(group)
        if total:
            total["achieved_range"] = [min(r["measured_accel"] for r in group),
                                       max(r["measured_accel"] for r in group)]
            total["clipped_cases"] = sum(r["clipping"] is not None for r in group)
        by_request[str(a)] = total
    exclusions = [x for run in runs for x in run["excluded_records"]]
    required_counts = len(ids)*len(VERIFY_SPEEDS)*len(VERIFY_ACCELS)
    gate_passes = (len(steady)==required_counts and
                   all(per_kind["steady"][k] <= v for k,v in ERROR_GATE.items()))
    result = dict(calibration_sha256=digest(coeff_file), validation_scene_count=len(ids),
        threshold_is_diagnostic_not_physical_bound=True, limits=LIMITS,
        required_steady_count=required_counts, steady_gate=ERROR_GATE, steady_gate_passed=gate_passes,
        old_linear_model_on_same_heldout_pedals=error_summary(steady,old_model=True),
        calibrated_tracking=per_kind, by_request=by_request,
        by_scene={ident:error_summary([r for r in steady if r["scenario_id"]==ident])
                  for ident in sorted(ids)},
        excluded_records=exclusions, verification_reports_sha256={p.name:digest(p) for p in paths})
    save_new(output,result)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.ERROR)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode",required=True)
    c = sub.add_parser("collect")
    c.add_argument("--batch",type=int,choices=range(1,6),required=True)
    c.add_argument("--coefficients",type=Path)
    c.add_argument("--output",type=Path,required=True)
    for mode in ("fit","summarize"):
        p = sub.add_parser(mode)
        p.add_argument("--reports",nargs="+",type=Path,required=True)
        p.add_argument("--output",type=Path,required=True)
        if mode=="summarize":
            p.add_argument("--coefficients",type=Path,required=True)
    args = parser.parse_args()
    if args.mode == "collect":
        collect(args.batch,args.coefficients,args.output)
    elif args.mode == "fit":
        fit(args.reports,args.output)
    else:
        summarize(args.reports,args.coefficients,args.output)
