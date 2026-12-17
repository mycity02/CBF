import json
from pathlib import Path

import numpy as np
import pytest

from bmt.runtime_assurance.fsm import FSMHOCBF, SafetySupervisorFSM
from bmt.runtime_assurance.fsm_ablation import NoFSMHOCBF, NoFSMHOCBFPlugin
from bmt.runtime_assurance.types import CBFConfig, Control2D, RoadGeometry, VehicleState2D


CFG = CBFConfig.from_mapping(json.loads(
    (Path(__file__).resolve().parents[1] / "cfgs/rta_fsm_hocbf_geometric_guard.json").read_bytes()
))
ROAD = RoadGeometry(0.0, 6.0, 6.0)
NOMINAL = Control2D(1.0, 0.0)


def car(name, x, speed, heading=0.0):
    return VehicleState2D(name, np.array([x, 0.0]), np.array([speed, 0.0]),
                          np.zeros(2), heading, 4.0, 2.0)


def test_no_fsm_preserves_barrier_rows_but_not_maneuver_references(monkeypatch):
    ego = car("ego", 0, 10)
    front, rear = car("front", 9, 6), car("rear", -7, 18)
    full = FSMHOCBF(CFG).filter(NOMINAL, ego, [front, rear], ROAD)
    assert full.mode.startswith("escape_")
    assert full.reference_control != NOMINAL

    def unexpected(*args, **kwargs):
        pytest.fail("The maneuver FSM should never be updated")

    monkeypatch.setattr(SafetySupervisorFSM, "update", unexpected)
    plugin = NoFSMHOCBFPlugin(CFG)
    assert plugin.describe()["config"] == CFG.to_dict()
    cbf = plugin.filter
    result = cbf.filter(NOMINAL, ego, [front, rear], ROAD)
    assert result.mode == "nominal" and result.reference_control == NOMINAL
    assert result.intervened and result.qp_solve_count >= 1
    assert result.action_guard_status is not None

    def rows(output):
        return {d.name: (d.priority_group, d.control_coefficients, d.lower_bound)
                for d in output.diagnostics}

    assert rows(result) == rows(full)
    assert rows(result)["vehicle:front"][0] == "primary"
    assert rows(result)["vehicle:rear"][0] == "rear"
    for obs in ([front], [rear], [], []):
        step = cbf.filter(NOMINAL, ego, obs, ROAD)
        assert step.reference_control == NOMINAL
        assert not step.fsm_transitioned and step.state_age_steps == 0
    cbf.reset()
    assert cbf.filter(NOMINAL, ego, [], ROAD).control == NOMINAL


def test_independent_low_speed_road_recovery_is_retained():
    ego = car("ego", 0, 0, heading=0.06)
    edge = RoadGeometry(0.0, 1.1, 3.0)
    command = Control2D(3.0, 0.1)
    full = FSMHOCBF(CFG).filter(command, ego, [], edge)
    ablated = NoFSMHOCBF(CFG).filter(command, ego, [], edge)
    assert full.reference_control != command
    assert ablated.reference_control == full.reference_control
    assert ablated.control == full.control
    assert ablated.action_guard_status == full.action_guard_status
