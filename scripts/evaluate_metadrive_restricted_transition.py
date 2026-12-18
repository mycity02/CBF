"""Paired diagnostic: activate the steering envelope before a slow-speed crossing."""

import argparse
from pathlib import Path
from unittest.mock import patch

import evaluate_metadrive_restricted_pair as base
from evaluate_waymo_native_holdout_batch import digest, save_new


# Diagnostic buffer, not a certified bound on simulator acceleration.
CROSSING_BRAKE = 6.5


class TransitionAudit(base.RestrictedAudit):
    def steering_bounds(self):
        projected_speed = self.actuator_frame().speed - CROSSING_BRAKE * self.dt
        if self.trace and projected_speed > base.SPEED_LIMIT:
            return -1.0, 1.0
        prev = self.previous_steer
        cap = max(base.STEER_LIMIT, abs(prev) - base.STEER_STEP / 2.0)
        return max(-cap, prev - base.STEER_STEP), min(cap, prev + base.STEER_STEP)


def run(batch, cases, output):
    def save(path, data):
        data["restriction_experiment"].update(
            early_activation="v_long - crossing_brake * dt <= low_speed_mps",
            crossing_brake_mps2=CROSSING_BRAKE,
            transition_evaluator_sha256=digest(__file__),
        )
        save_new(path, data)

    with patch.object(base, "RestrictedAudit", TransitionAudit), patch.object(base, "save_new", save):
        base.run(batch, cases, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, choices=base.paired.TARGETS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = (23, 29, 33) if args.batch == 2 else base.paired.TARGETS[args.batch]
    run(args.batch, cases, args.output)
