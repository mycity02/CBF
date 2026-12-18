from dataclasses import replace

import pytest

from bmt.runtime_assurance import fsm
from bmt.runtime_assurance.fsm_ablation import NoFSMHOCBF
from bmt.runtime_assurance.lateral_ablation import LongitudinalRearNoFSM, NoRearEscapeReference
from test_runtime_assurance_fsm_ablation import CFG, NOMINAL, ROAD, car
from test_runtime_assurance_action_guard import candidate, barrier


def test_longitudinal_arm_uses_primary_safe_steering_and_keeps_rear_row(monkeypatch):
    ego, front, rear = car("ego", 0, 10), car("front", 9, 6), car("rear", -7, 18)
    # The road/side constraints may require a steer away from nominal;
    # the rear row prefers even more steering at this same state.
    rows = [barrier("vehicle:front", "vehicle", [0, 1], .01),
            barrier("vehicle:rear", "vehicle", [1, 80], 2.5)]
    def build(self, ego, obstacles, road):
        return [b for b in rows if any(f"vehicle:{v.name}" == b.diagnostic.name for v in obstacles)]
    monkeypatch.setattr(fsm.FSMHOCBF, "_build_barriers", build)
    baseline = NoFSMHOCBF(CFG).filter(NOMINAL, ego, [front, rear], ROAD)
    controller = LongitudinalRearNoFSM(CFG)
    prior = controller.filter(NOMINAL, ego, [front], ROAD)
    ablated = controller.filter(NOMINAL, ego, [front, rear], ROAD)
    assert baseline.control.curvature > prior.control.curvature
    assert prior.control.curvature == pytest.approx(.01)
    assert ablated.control.curvature == prior.control.curvature
    assert ablated.control.acceleration > prior.control.acceleration
    assert ablated.control.acceleration == pytest.approx(1.7)
    assert ablated.hard_feasible and ablated.mode == "nominal"
    assert any(d.name == "vehicle:rear" for d in ablated.diagnostics)


def test_rear_only_classification_does_not_remove_oblique_cut_in(monkeypatch):
    ego, approaching = car("ego", 0, 10), car("other", -7, 18, heading=1.0)
    cfg = replace(CFG, activation_require_current_lateral_overlap=False)
    controller = LongitudinalRearNoFSM(cfg)
    monkeypatch.setattr(controller, "_current_active_obstacles", lambda *a: [approaching])
    ablated = controller.filter(NOMINAL, ego, [approaching], ROAD)
    assert controller.locked_curvature is None
    assert any(d.name == "vehicle:other" and d.priority_group == "primary" for d in ablated.diagnostics)


def test_emergency_candidate_cannot_bypass_fixed_curvature():
    controller = LongitudinalRearNoFSM(CFG)
    controller.locked_curvature = .03
    result = controller._guard_action(candidate(-1, -.2), [])
    assert result.control.curvature == .03


def test_fixed_steering_does_not_trade_primary_safety_for_rear_acceleration(monkeypatch):
    ego, front, rear = car("ego", 0, 10), car("front", 9, 6), car("rear", -7, 18)
    rows = [barrier("vehicle:front", "vehicle", [-1, 0], 0),
            barrier("vehicle:rear", "vehicle", [1, 80], 2.5)]

    def build(self, ego, obstacles, road):
        return [b for b in rows if any(f"vehicle:{v.name}" == b.diagnostic.name for v in obstacles)]

    monkeypatch.setattr(fsm.FSMHOCBF, "_build_barriers", build)
    unrestricted = NoFSMHOCBF(CFG).filter(NOMINAL, ego, [front, rear], ROAD)
    ablated = LongitudinalRearNoFSM(CFG).filter(NOMINAL, ego, [front, rear], ROAD)
    assert unrestricted.hard_feasible and unrestricted.control.curvature > 0
    assert ablated.control.acceleration <= CFG.constraint_tolerance
    assert ablated.control.curvature == 0 and ablated.mandatory_feasible
    assert not ablated.hard_feasible


def test_escape_reference_ablation_keeps_fsm_decision_and_safety_rows():
    ego = car("ego", 0, 10)
    obs = [car("front", 9, 6), car("rear", -7, 18)]
    full = fsm.FSMHOCBF(CFG).filter(NOMINAL, ego, obs, ROAD)
    ablated = NoRearEscapeReference(CFG).filter(NOMINAL, ego, obs, ROAD)
    assert full.mode.startswith("escape_") and full.mode == ablated.mode
    assert full.transition_reason == ablated.transition_reason
    assert full.reference_control != NOMINAL
    assert ablated.reference_control == NOMINAL
    def rows(result):
        return [(d.name, d.priority_group, d.control_coefficients, d.lower_bound) for d in result.diagnostics]
    assert rows(ablated) == rows(full)
