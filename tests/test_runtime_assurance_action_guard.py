import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bmt.runtime_assurance import fsm
from bmt.runtime_assurance.cbf2d import _Barrier
from bmt.runtime_assurance.fsm import FSMHOCBF
from bmt.runtime_assurance.qp import LinearConstraint
from bmt.runtime_assurance.types import (
    BarrierDiagnostic, CBFConfig, Control2D, FilterResult, RoadGeometry, VehicleState2D,
)


CONFIG = CBFConfig(fsm_geometric_rear_escape=True, fsm_nonrear_action_guard=True)
ROAD = RoadGeometry(heading=0.0, left_clearance=6.0, right_clearance=6.0)


def candidate(a, k=0.0):
    command = Control2D(a, k)
    return FilterResult(command, command, "brake", False, True, 0.0, 1.0, qp_solve_count=1)


def barrier(name, kind, coefficients, lower):
    diag_kind = "vehicle" if kind == "rear" else kind
    return _Barrier(LinearConstraint(coefficients, lower, name, kind),
                    BarrierDiagnostic(name, diag_kind, 1.0, 0.0, 1.0))


def car(name, x, speed, heading=0.0):
    return VehicleState2D(name, np.array([x, 0.0]), np.array([speed, 0.0]),
                          np.zeros(2), heading, 4.0, 2.0)


def no_solve(*args, **kwargs):
    pytest.fail("this action-guard path must not start a projection")


def test_primary_safe_candidate_passes_without_a_solve_even_if_rear_is_violated(monkeypatch):
    monkeypatch.setattr(fsm, "solve_weighted_projection", no_solve)
    monkeypatch.setattr(fsm, "solve_prioritized_projection", no_solve)
    legacy = candidate(-1.0)
    rows = [barrier("front", "vehicle", [-1, 0], 0.5),
            barrier("rear", "rear", [1, 0], 1.5)]
    result = FSMHOCBF(CONFIG)._guard_action(legacy, rows)
    assert result.control == legacy.control
    assert result.qp_solve_count == legacy.qp_solve_count
    assert result.action_guard_status == "passed"
    assert result.mandatory_feasible and not result.hard_feasible
    assert result.to_telemetry()["rta_action_guard_status"] == "passed"


def test_correction_satisfies_all_primary_rows_before_relaxing_rear():
    rows = [
        barrier("front", "vehicle", [-1, 0], 1.0),
        barrier("side", "vehicle", [0, -1], 0.0),
        barrier("road:right", "road", [0, 1], -0.05),
        barrier("rear", "rear", [1, 0], 2.0),
    ]
    result = FSMHOCBF(CONFIG)._guard_action(candidate(2.0, 0.2), rows)
    assert result.action_guard_status == "corrected"
    assert result.control.as_array() == pytest.approx([-1.0, 0.0])
    assert result.mandatory_feasible and not result.hard_feasible
    assert result.intervened and result.fallback_mode == "action_guard+relaxed_rear"
    assert all(d.residual >= -CONFIG.constraint_tolerance
               for d in result.diagnostics if d.priority_group == "primary")
    assert next(d for d in result.diagnostics if d.priority_group == "rear").residual < 0.0


def test_correction_respects_rear_when_joint_solution_exists():
    rows = [barrier("side", "vehicle", [0, -1], -0.1),
            barrier("rear", "rear", [1, 0], 1.5)]
    result = FSMHOCBF(CONFIG)._guard_action(candidate(0.5, 0.2), rows)
    assert result.action_guard_status == "corrected"
    assert result.hard_feasible and result.mandatory_feasible
    assert result.control.as_array() == pytest.approx([1.5, 0.1])


def test_empty_primary_set_retains_bounded_emergency_without_a_second_solve(monkeypatch):
    monkeypatch.setattr(fsm, "solve_prioritized_projection", no_solve)
    requested = candidate(1.8, 0.1)
    old = replace(requested, fallback_mode="legacy_emergency")
    rows = [barrier("front", "vehicle", [-1, 0], 2.0),
            barrier("side", "vehicle", [1, 0], 0.0)]
    result = FSMHOCBF(CONFIG)._guard_action(old, rows)
    assert result.action_guard_status == "primary_infeasible"
    assert not result.mandatory_feasible and not result.hard_feasible
    assert result.control == old.control
    assert result.fallback_mode == "action_guard_primary_infeasible+legacy_emergency"
    assert result.qp_solve_count == old.qp_solve_count + 1


def test_even_inactive_passthrough_gets_checked_against_raw_road_and_input_box(monkeypatch):
    cbf = FSMHOCBF(replace(CONFIG, passthrough_without_active_obstacle=True))
    road_row = barrier("road:left", "road", [0, -1], -0.1)
    monkeypatch.setattr(cbf, "_build_barriers", lambda **kwargs: [road_row])
    result = cbf.filter(Control2D(10.0, 0.2), car("ego", 0, 10), [], ROAD)
    assert result.action_guard_status == "corrected"
    assert result.control.as_array() == pytest.approx([CONFIG.max_acceleration, 0.1])
    assert result.hard_feasible and result.qp_solve_count == 1


def test_legacy_low_speed_recovery_is_not_mistaken_for_raw_road_feasibility():
    cfg = replace(CONFIG, fsm_road_recovery_max_initial_penetration=0.1)
    ego = car("ego", 0, 0.0, heading=0.06)
    road = RoadGeometry(0.0, 1.15, 3.0)
    nominal = Control2D(2.0, 0.1)
    old = FSMHOCBF(replace(cfg, fsm_nonrear_action_guard=False)).filter(nominal, ego, [], road)
    assert old.fallback_mode == "road_recovery_fail_stop"
    result = FSMHOCBF(cfg).filter(nominal, ego, [], road)
    assert result.action_guard_status == "primary_infeasible"
    assert result.qp_solve_count == old.qp_solve_count + 1
    assert result.control == old.control
    assert not result.mandatory_feasible and not result.hard_feasible


def test_guard_preset_is_opt_in_and_alternative_to_strict_priority():
    cfgs = Path(__file__).resolve().parents[1] / "cfgs"
    base = CBFConfig.from_mapping(json.loads((cfgs / "rta_fsm_hocbf_geometric.json").read_text()))
    guarded = CBFConfig.from_mapping(json.loads((cfgs / "rta_fsm_hocbf_geometric_guard.json").read_text()))
    assert guarded == replace(base, fsm_nonrear_action_guard=True)
    assert not base.fsm_nonrear_action_guard
    with pytest.raises(ValueError, match="alternative modes"):
        replace(guarded, fsm_prioritize_nonrear_safety=True)
