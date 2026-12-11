import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bmt.runtime_assurance.fsm import FSMHOCBF, FSMState
from bmt.runtime_assurance.types import CBFConfig, Control2D, RoadGeometry, VehicleState2D


NOMINAL = Control2D(1.0, 0.0)
GEOMETRIC = CBFConfig(fsm_geometric_rear_escape=True, other_accel_uncertainty=0.0)


def car(name, longitudinal, lateral, speed, heading=0.0):
    return VehicleState2D(
        name, np.array([longitudinal, lateral]), np.array([speed, 0.0]),
        np.zeros(2), heading, 4.0, 2.0,
    )


def test_rear_escape_rejects_two_narrow_sides_without_requesting_a_hard_brake():
    ego, rear = car("ego", 0, 0, 10), car("rear", -7, 0, 18)
    narrow = RoadGeometry(0.0, 1.35, 1.35)
    old = FSMHOCBF(replace(GEOMETRIC, fsm_geometric_rear_escape=False))
    legacy = old.filter(NOMINAL, ego, [rear], narrow)
    geometric = FSMHOCBF(GEOMETRIC).filter(NOMINAL, ego, [rear], narrow)

    assert legacy.mode == "escape_left"
    assert legacy.fsm_left_margin > 0.0 and legacy.fsm_right_margin > 0.0
    assert geometric.transition_reason == "rear_threat_no_escape_corridor"
    assert geometric.fsm_left_margin == pytest.approx((0.15 - 2.25) / 2.0)
    assert geometric.fsm_right_margin == geometric.fsm_left_margin
    assert geometric.reference_control == NOMINAL  # Rear-only fallback uses the same reference.
    assert geometric.qp_solve_count == legacy.qp_solve_count == 1
    assert any(d.kind == "vehicle" and d.name.endswith(":rear") for d in geometric.diagnostics)


def test_offset_rear_requires_less_room_in_the_opposite_direction():
    ego, rear = car("ego", 0, 0, 10), car("rear", -7, 0.75, 18)
    result = FSMHOCBF(GEOMETRIC).filter(NOMINAL, ego, [rear], RoadGeometry(0.0, 3.5, 3.5))
    assert result.transition_reason == "rear_threat_right_only"
    assert result.fsm_left_margin == pytest.approx((2.3 - 3.0) / 2.0)
    assert result.fsm_right_margin == pytest.approx((2.3 - 1.5) / 2.0)


def test_alongside_vehicle_blocks_the_sweep_before_the_road_edge():
    ego, rear = car("ego", 0, 0, 10), car("rear", -7, 0, 18)
    alongside = car("side", 0, 3.2, 10)
    road = RoadGeometry(0.0, 6.0, 6.0)
    result = FSMHOCBF(GEOMETRIC).filter(NOMINAL, ego, [rear, alongside], road)
    assert result.transition_reason == "rear_threat_right_only"
    assert result.fsm_left_margin == pytest.approx((0.95 - 2.25) / 2.0)
    assert result.fsm_right_margin == pytest.approx((4.8 - 2.25) / 2.0)


def test_margins_use_the_projected_footprints_of_all_rear_threats():
    ego = car("ego", 0, 0, 10)
    tilted = car("tilted", -8, 0.4, 18, heading=np.pi / 2.0)
    offset = car("offset", -9, -1.0, 18)
    rears = [tilted, offset]
    cbf = FSMHOCBF(GEOMETRIC)
    road = RoadGeometry(0.0, 5.0, 5.0)
    # The wider projection of tilted sets the left demand; offset sets the right demand.
    expected = ((3.8 - 3.65) / 2.0, (3.8 - 3.25) / 2.0)
    assert cbf._geometric_rear_margins(ego, rears, rears, road) == pytest.approx(expected)

    yaw = 0.37
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])

    def rotate(vehicle):
        return replace(vehicle, position=rotation @ vehicle.position, heading=vehicle.heading + yaw)

    rotated = [rotate(rear) for rear in rears]
    assert cbf._geometric_rear_margins(
        rotate(ego), rotated, rotated, replace(road, heading=yaw),
    ) == pytest.approx(expected)


@pytest.mark.parametrize("missing", [None, float("inf"), float("nan")])
def test_unknown_boundary_is_not_counted_as_an_open_side(missing):
    ego, rear = car("ego", 0, 0, 10), car("rear", -7, 0, 18)
    result = FSMHOCBF(GEOMETRIC).filter(NOMINAL, ego, [rear], RoadGeometry(0.0, missing, 5.0))
    assert result.transition_reason == "rear_threat_right_only"
    assert np.isfinite(result.fsm_left_margin) and result.fsm_left_margin < 0.0


def test_geometry_is_retained_during_rear_clearance_hysteresis():
    cbf = FSMHOCBF(GEOMETRIC)
    ego, rear = car("ego", 0, 0, 10), car("rear", -7, 0, 18)
    road = RoadGeometry(0.0, 5.0, 5.0)
    assert cbf.filter(NOMINAL, ego, [rear], road).mode == FSMState.ESCAPE_LEFT.value
    longitudinal_extent = cbf._combined_extents(ego, rear, road.tangent, road.left_normal)[0]
    receding_risk = car("rear", -2.0 * longitudinal_extent, 0, 10)
    assessment = cbf._assess_threats(ego, [receding_risk], [receding_risk], road, NOMINAL)
    assert not assessment.rear_threat and not assessment.rear_clear
    assert assessment.left_margin == pytest.approx((3.8 - 2.25) / 2.0)


def test_front_only_behavior_is_unchanged():
    ego, front = car("ego", 0, 0, 10), car("front", 7, 0, 2)
    road = RoadGeometry(0.0, 6.0, 5.0)
    old = FSMHOCBF(replace(GEOMETRIC, fsm_geometric_rear_escape=False))
    new = FSMHOCBF(GEOMETRIC)
    assert new.filter(NOMINAL, ego, [front], road).to_telemetry() == old.filter(
        NOMINAL, ego, [front], road,
    ).to_telemetry()


def test_new_preset_changes_only_the_geometric_selector():
    configs = Path(__file__).resolve().parents[1] / "cfgs"
    old = CBFConfig.from_mapping(json.loads((configs / "rta_fsm_hocbf_default.json").read_text()))
    new = CBFConfig.from_mapping(json.loads((configs / "rta_fsm_hocbf_geometric.json").read_text()))
    assert not old.fsm_geometric_rear_escape
    assert new == replace(old, fsm_geometric_rear_escape=True)
