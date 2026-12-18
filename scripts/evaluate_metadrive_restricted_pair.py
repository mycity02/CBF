"""Isolated paired probe with fixed force and shared low-speed steering bounds."""

import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

import evaluate_metadrive_calibrated_pair as paired
from bmt.runtime_assurance import fsm
from bmt.runtime_assurance.types import Control2D
from evaluate_waymo_native_holdout_batch import digest, save_new


FORCE = 29.0
DRIVE = 825.0
STEER_LIMIT = .35
STEER_STEP = .15
SPEED_LIMIT = 5.0


class RestrictedAudit(paired.PairAudit):
    def reset(self, *, seed):
        obs, info = super().reset(seed=seed)
        self.env.agent.config["max_engine_force"] = DRIVE
        self.env.agent.config["max_brake_force"] = FORCE
        self.previous_steer = 0.0
        return obs, info

    def steering_bounds(self):
        if self.trace and self.actuator_frame().speed > SPEED_LIMIT:
            return -1.0, 1.0
        prev = self.previous_steer
        # On entering low speed, approach the absolute cap without demanding
        # an instantaneous change beyond the slew limit.
        cap = max(STEER_LIMIT, abs(prev)-STEER_STEP/2.)
        return max(-cap,prev-STEER_STEP), min(cap,prev+STEER_STEP)

    def step(self, action):
        action = np.asarray(action,dtype=np.float32).copy()
        lo, hi = self.steering_bounds()
        if self.arm == "calibrated_td3":
            action[0] = np.clip(action[0],lo,hi)
        elif not lo-1e-6 <= action[0] <= hi+1e-6:
            raise RuntimeError(f"QP produced steering {action[0]} outside [{lo}, {hi}]")
        obs = super().step(action)
        self.previous_steer = float(action[0])
        self.trace[-1]["steering_bounds"] = [lo,hi]
        return obs


class WindowFSM(fsm.FSMHOCBF):
    """Inject the actuator window into every projection, including the guard."""

    def filter(self, nominal_control, ego, obstacles, road):
        lo, hi = self.curvature_window

        def bounded(solver):
            def solve(**kwargs):
                lower = np.array(kwargs["lower_bounds"],copy=True)
                upper = np.array(kwargs["upper_bounds"],copy=True)
                lower[1],upper[1] = max(lower[1],lo),min(upper[1],hi)
                if lower[1]>upper[1]:
                    raise RuntimeError("Empty actuator steering window")
                return solver(**dict(kwargs,lower_bounds=lower,upper_bounds=upper))
            return solve

        with patch.object(fsm,"solve_weighted_projection",bounded(fsm.solve_weighted_projection)), \
             patch.object(fsm,"solve_prioritized_projection",bounded(fsm.solve_prioritized_projection)):
            return super().filter(nominal_control,ego,obstacles,road)

    def _guard_action(self, legacy, raw_barriers):
        # Road-recovery fallback can bypass the primary QP. For that candidate,
        # restrict the actuator *before* the original guard verifies/corrects it.
        old = legacy.control
        k = float(np.clip(old.curvature,*self.curvature_window))
        if k != old.curvature:
            legacy = replace(legacy,control=Control2D(old.acceleration,k))
        return super()._guard_action(legacy,raw_barriers)


class RestrictedFSM(paired.CalibratedFSM):
    def _make_filter(self, config):
        return WindowFSM(config)

    def filter_action(self, env, nominal_action):
        ego = self._ego_vehicle(env)
        lo, hi = env.steering_bounds()
        angle, length = self._max_steering_radians(ego),self._wheelbase(ego)
        k_cap = min(self.config.max_curvature,np.tan(angle)/length)
        windows = np.tan(np.asarray([lo,hi])*angle)/length
        self.filter.curvature_window = tuple(np.clip(windows,-k_cap,k_cap))
        return super().filter_action(env,nominal_action)

    def _action_to_control(self, action, ego_object):
        control, k_cap = super()._action_to_control(action,ego_object)
        return Control2D(control.acceleration,float(np.clip(control.curvature,*self.filter.curvature_window))),k_cap


def run(batch, cases, output):
    def save(path,data):
        save_new(path,dict(data,restriction_experiment=dict(
            max_engine_force=DRIVE, max_brake_force=FORCE, low_speed_mps=SPEED_LIMIT,
            steering_cap=STEER_LIMIT, steering_delta_cap=STEER_STEP,
            evaluator_sha256=digest(__file__),not_a_hard_measured_acceleration_guarantee=True,
        )))

    with patch.object(paired,"PairAudit",RestrictedAudit), patch.object(paired,"CalibratedFSM",RestrictedFSM), \
         patch.object(paired,"ARMS",("calibrated_td3","calibrated_rta")), patch.object(paired,"save_new",save):
        paired.run(batch,cases,output)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch",type=int,choices=paired.TARGETS,required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.smoke and a.batch!=2:
        p.error("smoke is b02 i33")
    run(a.batch,(33,) if a.smoke else paired.TARGETS[a.batch],a.output)
