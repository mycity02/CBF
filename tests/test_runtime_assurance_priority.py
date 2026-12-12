import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bmt.runtime_assurance.fsm import FSMHOCBF, _RoadRecoveryDecision
from bmt.runtime_assurance.qp import LinearConstraint, solve_prioritized_projection
from bmt.runtime_assurance.types import CBFConfig, Control2D, RoadGeometry, VehicleState2D


CONFIG = CBFConfig(
    fsm_geometric_rear_escape=True,
    fsm_prioritize_nonrear_safety=True,
    other_accel_uncertainty=0.0,
)
ROAD = RoadGeometry(heading=0.0, left_clearance=6.0, right_clearance=6.0)
NOMINAL = Control2D(1.0, 0.0)


def car(name, s, d, speed, *, lateral_speed=0.0, heading=0.0, kind="vehicle"):
    return VehicleState2D(
        name, np.array([s, d]), np.array([speed, lateral_speed]),
        np.zeros(2), heading, 4.0, 2.0, kind=kind,
    )


def assert_primary_satisfied(result):
    assert result.mandatory_feasible
    assert all(
        item.residual >= -CONFIG.constraint_tolerance
        for item in result.diagnostics if item.priority_group == "primary"
    )


def test_only_rear_is_relaxed_when_accelerating_would_conflict_with_front_protection():
    ego = car("ego", 0, 0, 10)
    front, rear = car("front", 6, 0, 9), car("rear", -6, 0, 11)
    result = FSMHOCBF(CONFIG).filter(NOMINAL, ego, [front, rear], ROAD)
    by_name = {item.name: item for item in result.diagnostics}

    assert not result.hard_feasible
    assert result.fallback_mode == "relaxed_rear"
    assert result.control.acceleration < 0.0
    assert_primary_satisfied(result)
    assert by_name["vehicle:front"].priority_group == "primary"
    assert by_name["vehicle:rear"].priority_group == "rear"
    assert by_name["vehicle:rear"].residual < 0.0
    assert by_name["vehicle:rear"].to_dict()["priority_group"] == "rear"


@pytest.mark.parametrize(
    "target, is_rear",
    [
        (car("following", -7, 0.2, 13), True),
        (car("front", 7, 0, 8), False),
        (car("flank", -7, -1.5, 13), False),
        (car("alongside", -2, -2, 13), False),
        (car("overlapping", -3, 0, 13), False),
        (car("cut_in", -6, -0.8, 11, lateral_speed=2.0), False),
        (car("crossing", -6, 0.1, 13, heading=np.pi / 2), False),
        (car("vru", -7, 0, 13, kind="cyclist"), False),
        (car("receding", -7, 0, 8), False),
    ],
)
def test_only_unambiguously_aligned_closing_followers_are_relaxable(target, is_rear):
    cbf = FSMHOCBF(CONFIG)
    ego = car("ego", 0, 0, 10)
    barrier = cbf._vehicle_barrier(ego, target, ROAD)
    [grouped] = cbf._group_rear_only_barriers(ego, [target], ROAD, [barrier])
    assert grouped.constraint.kind == ("rear" if is_rear else "vehicle")
    assert grouped.constraint.lower == barrier.constraint.lower
    assert grouped.constraint.coefficients == pytest.approx(barrier.constraint.coefficients)
    assert grouped.diagnostic.kind == "vehicle"


def test_primary_infeasible_is_explicit_when_front_constraint_cannot_be_met():
    cbf = FSMHOCBF(CONFIG)
    ego = car("ego", 0, 0, 10)
    front = car("front", 5, 0, 0)
    rear = car("rear", -6, 0, 11)
    result = cbf.filter(NOMINAL, ego, [front, rear], ROAD)
    assert result.fallback_mode == "primary_infeasible"
    assert not result.hard_feasible and not result.mandatory_feasible
    assert result.control.acceleration == pytest.approx(CONFIG.min_acceleration, abs=1e-4)
    assert any(
        b.name == "vehicle:front" and b.priority_group == "primary" and b.residual < 0.0
        for b in result.diagnostics
    )


@pytest.mark.parametrize("precondition", [False, True])
def test_infeasible_primary_minimax_does_not_trade_safety_for_tracking_or_rear(precondition):
    front = LinearConstraint([-1.0, 0.0], 1.0, "front", "vehicle")
    road = LinearConstraint([1.0, 0.0], 1.0, "road", "road")
    rear = LinearConstraint([1.0, 0.0], 3.0, "rear", "rear")
    solution = solve_prioritized_projection(
        np.array([3.0, 0.1]), np.array([3.0, 40.0]), [front, road, rear],
        np.array([-6.0, -0.3]), np.array([3.0, 0.3]),
        mandatory_kinds=("road", "vehicle"),
        precondition=precondition, minimize_mandatory_violation=True,
    )
    assert not solution.mandatory_feasible
    # Keeping acceleration at zero equally reduces both unavoidable deficits;
    # neither the nominal acceleration nor the rear row changes that optimum.
    assert solution.control == pytest.approx([0.0, 0.1], abs=1e-5)


def test_raw_road_barrier_stays_primary_even_in_low_speed_recovery():
    cbf = FSMHOCBF(CONFIG)
    road = RoadGeometry(heading=0.0, left_clearance=1.15, right_clearance=3.0)
    stopped_ego = car("ego", 0, 0, 0, heading=0.06)
    result = cbf.filter(NOMINAL, stopped_ego, [car("rear", -5, 0, 0.1)], road)

    assert cbf._road_recovery_barrier_name == "road:left"
    assert result.fallback_mode == "road_recovery_reference+primary_infeasible"
    assert not result.hard_feasible and not result.mandatory_feasible
    assert any(item.priority_group == "rear" for item in result.diagnostics)
    road_rows = [item for item in result.diagnostics if item.kind == "road"]
    assert all(item.priority_group == "primary" for item in road_rows)
    assert all(item.effective_h == item.nominal_h for item in road_rows)


@pytest.mark.parametrize("recovery_mode", ["road_recovery_conflict", "road_recovery_fail_stop"])
def test_other_road_recovery_fallbacks_cannot_bypass_the_same_priority_qp(monkeypatch, recovery_mode):
    cbf = FSMHOCBF(CONFIG)
    recovery = _RoadRecoveryDecision(reference=Control2D(2.0, 0.0), fallback_mode=recovery_mode)
    monkeypatch.setattr(cbf, "_road_recovery_reference", lambda *a, **kw: recovery)
    ego = car("ego", 0, 0, 10)
    result = cbf.filter(NOMINAL, ego, [car("front", 6, 0, 9), car("rear", -6, 0, 11)], ROAD)

    assert result.qp_solve_count == 1
    assert result.fallback_mode.endswith("+relaxed_rear")
    assert_primary_satisfied(result)


def test_full_feasible_solution_is_unchanged():
    ego, rear = car("ego", 0, 0, 10), car("rear", -8, 0, 10.5)
    baseline = FSMHOCBF(replace(CONFIG, fsm_prioritize_nonrear_safety=False))
    old = baseline.filter(NOMINAL, ego, [rear], ROAD)
    new = FSMHOCBF(CONFIG).filter(NOMINAL, ego, [rear], ROAD)
    assert old.hard_feasible and new.hard_feasible
    assert old.control.as_array() == pytest.approx(new.control.as_array())
    assert old.mode == new.mode


def test_priority_preset_changes_one_flag_from_frozen_geometric_config():
    cfgs = Path(__file__).resolve().parents[1] / "cfgs"
    baseline = CBFConfig.from_mapping(json.loads((cfgs / "rta_fsm_hocbf_geometric.json").read_text()))
    priority = CBFConfig.from_mapping(json.loads((cfgs / "rta_fsm_hocbf_geometric_priority.json").read_text()))
    assert not baseline.fsm_prioritize_nonrear_safety
    assert priority == replace(baseline, fsm_prioritize_nonrear_safety=True)
