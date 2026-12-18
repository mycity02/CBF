"""Opt-in 2x2 replay: longitudinal execution mapping and FSM-HOCBF-QP."""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit_waymo_rear_collisions import ContactAudit
from bmt.runtime_assurance.adaptive_plugin import FSMHOCBFPlugin
from bmt.runtime_assurance.metrics import control_step_seconds
from bmt.runtime_assurance.types import CBFConfig, Control2D
from calibrate_metadrive_longitudinal import (
    LIMITS,
    accel_to_pedal,
    forward,
    native_gains,
    planar_velocity,
    read,
)
from evaluate_waymo_native_holdout_batch import FULL, REFERENCE, contact_events, digest, save_new


CAMPAIGN = ROOT / "analysis_outputs/waymo_native_holdout500/summary.json"
CALIBRATION = ROOT / "analysis_outputs/longitudinal_calibration_v1"
TARGETS = {1: (24,), 2: (23, 29), 4: (22, 26, 78), 5: (13, 35)}
ARMS = ("legacy_td3", "legacy_rta", "calibrated_td3", "calibrated_rta")


@dataclass(frozen=True)
class ActuatorFrame:
    """One control period's longitudinal map, shared by both calibrated arms."""

    plant: dict
    multipliers: tuple
    speed: float

    @classmethod
    def from_ego(cls, ego, dt, multipliers):
        cfg = ego.engine.global_config
        physics_dt = float(cfg["physics_world_step_size"])
        if ego.enable_reverse or not np.isclose(dt, physics_dt * cfg["decision_repeat"]):
            raise ValueError("Calibration requires the non-reversing reference vehicle and clock")
        plant = ego.get_dynamics_parameters()
        plant.update(body_mass=float(ego.chassis.node().getMass()), physics_step_seconds=physics_dt,
                     control_step_seconds=dt)
        speed = float(planar_velocity(ego) @ forward(ego))
        return cls(plant, tuple(multipliers), max(0.0, speed))

    @property
    def gains(self):
        return tuple(a * b for a, b in zip(native_gains(self.plant), self.multipliers))

    @property
    def bounds(self):
        return tuple(accel_to_pedal(goal, self.speed, self.plant, self.multipliers)[1]
                     for goal in LIMITS)

    @property
    def coast(self):
        # MetaDrive applies 2 brake impulse units per wheel with a zero pedal.
        return max(self.bounds[0], -8.0 / (self.plant["body_mass"] *
                                          self.plant["physics_step_seconds"]))

    def decode(self, pedal):
        drive, brake = self.gains
        command = np.clip(float(pedal), -1.0, 1.0)
        if command == 0.0:
            return self.coast
        return float(np.clip(command * (drive if command > 0.0 else brake), *self.bounds))

    def encode(self, accel):
        if abs(accel - self.coast) <= 1e-10:
            return 0.0
        return accel_to_pedal(accel, self.speed, self.plant, self.multipliers)[0]


class TracedFSM(FSMHOCBFPlugin):
    def filter_action(self, env, nominal_action):
        action, telemetry = super().filter_action(env, nominal_action)
        env.rta_sample = {key: telemetry.get(key) for key in (
            "rta_nominal_action", "rta_nominal_acceleration", "rta_safe_acceleration",
            "rta_mode", "rta_hard_feasible", "rta_action_guard_status"
        )}
        return action, telemetry


class CalibratedFSM(TracedFSM):
    """Change only actuator coordinates/limits; keep the original FSM and guards."""

    def filter_action(self, env, nominal_action):
        self.actuator = env.actuator_frame()
        return super().filter_action(env, nominal_action)

    def _action_to_control(self, action, ego_object):
        legacy, k_max = super()._action_to_control(action, ego_object)
        return Control2D(self.actuator.decode(action[1]), legacy.curvature), k_max

    def _runtime_config(self, actual_max_curvature, ego_object=None):
        cfg = super()._runtime_config(actual_max_curvature, ego_object)
        lo, hi = self.actuator.bounds
        runtime = replace(cfg, min_acceleration=lo, max_acceleration=hi,
                          fsm_brake_acceleration=max(lo, cfg.fsm_brake_acceleration),
                          fsm_road_recovery_acceleration=min(hi, cfg.fsm_road_recovery_acceleration))
        # Avoid resetting the supervisor when a speed-dependent bound changes.
        self.filter.config = runtime
        self.filter.supervisor.config = runtime
        return runtime

    def _control_to_action(self, control, ego_object, actual_max_curvature):
        action = super()._control_to_action(control, ego_object, actual_max_curvature)
        action[1] = self.actuator.encode(control.acceleration)
        return action


class PairAudit(ContactAudit):
    def __init__(self, env, ids, arm, multipliers):
        super().__init__(env, ids)
        self.arm = arm
        self.dt = control_step_seconds(env)
        self.multipliers = multipliers
        self.trace = []
        self.rta_sample = None

    def reset(self, *, seed):
        # Documented limitation: selected-case resets can differ from the
        # original serial 100-scene run, but all four arms use the same reset.
        self.resets = list(self.ids[:seed])
        self.trace.clear()
        self.rta_sample = None
        return super().reset(seed=seed)

    def actuator_frame(self):
        return ActuatorFrame.from_ego(self.env.agent, self.dt, self.multipliers)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).copy()
        rta = self.rta_sample or {}
        self.rta_sample = None
        nominal_pedal = rta["rta_nominal_action"][1] if rta else float(action[1])
        bounds = LIMITS
        if self.arm.startswith("calibrated"):
            frame = self.actuator_frame()
            nominal = frame.decode(nominal_pedal)
            bounds = frame.bounds
            if self.arm == "calibrated_td3":
                action[1] = frame.encode(nominal)
            command = float(rta.get("rta_safe_acceleration", nominal))
            if not bounds[0] - 1e-6 <= command <= bounds[1] + 1e-6:
                raise RuntimeError("Command is outside the shared actuator bounds")
        else:
            nominal = nominal_pedal * (6.0 if nominal_pedal < 0.0 else 3.0)
            command = float(rta.get("rta_safe_acceleration", nominal))
        ego = self.env.agent
        heading = forward(ego)
        speed_before = float(planar_velocity(ego) @ heading)
        result = super().step(action)
        speed_after = float(planar_velocity(ego) @ heading)
        info = result[4]
        self.trace.append(dict(
            step=self.control_step, pedal_td3=nominal_pedal, pedal_sent=float(action[1]),
            steering_sent=float(action[0]), nominal_accel=nominal, requested_accel=command,
            achieved_accel=(speed_after-speed_before)/self.dt, speed_before=speed_before,
            speed_after=speed_after, bounds=list(bounds), rta=rta,
            vehicle_contact=bool(self.step_contacts) or bool(info.get("crash_vehicle", False)),
            collision=bool(info.get("crash", False)), out_of_road=bool(info.get("out_of_road", False)),
        ))
        return result


def summarize_episode(episode, hit_audit, trace):
    events = contact_events(hit_audit)
    rear = next((h for h in hit_audit["physical_contacts"] if h["strict_rear"]), None)
    contact = episode["collision"] or bool(hit_audit["physical_contacts"])
    out = episode["out_of_road"] or any(r["out_of_road"] for r in trace)
    eligible = [r for r in trace if not r["vehicle_contact"] and not r["collision"]]
    # Don't use any steps after the first detected collision to score tracking.
    first_contact = next((r["step"] for r in trace if r["vehicle_contact"] or r["collision"]), len(trace)+1)
    eligible = [r for r in eligible if r["step"] < first_contact]
    errors = [abs(r["achieved_accel"]-r["requested_accel"]) for r in eligible]
    return dict(
        events=events, collision=contact, out_of_road=out, steps=episode["episode_length"],
        arrived=episode["arrive_dest"], safe_arrived=episode["arrive_dest"] and not (contact or out),
        first_rear_step=rear["step"] if rear else None, first_contact=first_contact if first_contact <= len(trace) else None,
        mean_speed=episode["avg_speed_mps"], completion=episode["route_completion"],
        rta_infeasible_steps=episode.get("rta_infeasible_steps"),
        tracking_scored=len(eligible), tracking_mae=float(np.mean(errors)) if errors else None,
        tracking_p95=float(np.quantile(errors, .95)) if errors else None,
        strongest_brake_before_contact=min((r["achieved_accel"] for r in eligible), default=None),
    )


def run(batch, targets, output):
    import torch
    from eval_td3_policy import build_eval_env, load_td3_model
    from eval_td3_policy_rta import evaluate
    import json

    if output.exists():
        raise FileExistsError(output)
    coeff_file = CALIBRATION / "coefficients.json"
    cal = read(coeff_file)
    validation = read(CALIBRATION / "validation_summary.json")
    assert validation["steady_gate_passed"] and validation["calibration_sha256"] == digest(coeff_file)
    assert tuple(cal["physical_command_limits"]) == LIMITS
    reference = read(REFERENCE)
    archive = read(CAMPAIGN)
    source = archive["batches"][batch - 1]
    manifest = Path(source["manifest"])
    episodes = read(manifest)["scenarios"]
    ids = [row["scenario_id"] for row in episodes]
    assert digest(manifest) == source["manifest_sha256"]
    checkpoint = Path(reference["checkpoint"])
    assert digest(checkpoint) == reference["checkpoint_sha256"]
    assert digest(FULL) == reference["full_config_sha256"]
    assert digest(ROOT / "bmt/runtime_assurance/qp.py") == archive["serial_qp_sha256"]
    original = read(ROOT / source["serial_report"])
    config = CBFConfig.from_mapping(read(FULL))
    assert (config.min_acceleration, config.max_acceleration) == LIMITS
    torch.set_num_threads(1)
    model = load_td3_model(checkpoint, "cpu")
    all_rows = []
    for i in targets:
        for arm in ARMS:
            env, count = build_eval_env(manifest.parent, original["environment_config"]["horizon"],
                                        crash_vehicle_done=False)
            audit = PairAudit(env, ids, arm, cal["multipliers"])
            try:
                assert count == len(ids)
                assert json.loads(json.dumps(env.config.get_dict(),default=repr)) == original["environment_config"]
                plugin = (CalibratedFSM(config) if arm == "calibrated_rta" else
                          TracedFSM(config) if arm == "legacy_rta" else None)
                _, evaluated = evaluate(model, audit, 1, i, count, True, plugin)
                assert len(evaluated) == len(audit.audits) == 1
                ep, hits = evaluated[0], audit.audits[0]
                assert ep["scenario_index"] == i and hits["scenario_id"] == ids[i]
                assert ep["episode_length"] == len(audit.trace)
                result = summarize_episode(ep, hits, audit.trace)
                print("PAIR " + json.dumps(dict(batch=batch,index=i,arm=arm,**result)),flush=True)
                all_rows.append(dict(batch=batch,index=i,id=ids[i],arm=arm,
                                     outcome=result,episode=ep,contact=hits,trace=audit.trace))
            finally:
                audit.close()
    save_new(output,dict(
        batch=batch, scenario_indices=targets, subset="diagnostic, selected by prior FSM ablation outcomes",
        not_population_estimate=True, same_checkpoint_sha256=digest(checkpoint),
        calibration_sha256=digest(coeff_file), config_sha256=digest(FULL),
        evaluator_sha256=digest(__file__), manifest_sha256=digest(manifest),
        runtime_model_sha256={str(p.relative_to(ROOT)):digest(p) for p in (
            ROOT/"bmt/runtime_assurance/fsm.py", ROOT/"bmt/runtime_assurance/qp.py")},
        actuator_limits=LIMITS, arms=ARMS, rows=all_rows,
    ))
    print(f"Saved {output}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, choices=TARGETS, required=True)
    parser.add_argument("--smoke", action="store_true", help="B02 i33 only, excluded from --batch 2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.smoke and args.batch != 2:
        parser.error("Smoke case is in batch 2")
    run(args.batch, (33,) if args.smoke else TARGETS[args.batch], args.output)
