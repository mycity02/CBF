"""Opt-in ablations of the two ways rear protection can generate steering."""

from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from bmt.runtime_assurance import fsm
from bmt.runtime_assurance.adaptive_plugin import FSMHOCBFPlugin
from bmt.runtime_assurance.fsm_ablation import NoFSMHOCBF


class LongitudinalRearNoFSM(NoFSMHOCBF):
    """Only same-state non-rear safety may set curvature; keep rear barriers."""

    def filter(self, nominal_control, ego, obstacles, road):
        # First find the steering command the same non-rear filter would
        # issue at THIS state. Retain all primary rows and road recovery.
        previous_recovery = self._road_recovery_barrier_name
        self._removed_rows = 0
        self._primary_pass = True
        self.locked_curvature = None
        try:
            primary = super().filter(nominal_control, ego, obstacles, road)
        finally:
            self._primary_pass = False
        if not self._removed_rows:
            return primary  # Exact original behavior without pure rear rows.

        self._road_recovery_barrier_name = previous_recovery
        self.locked_curvature = curvature = primary.control.curvature

        def lock(solver):
            def solve(**kwargs):
                lower = np.array(kwargs["lower_bounds"], copy=True)
                upper = np.array(kwargs["upper_bounds"], copy=True)
                lower[1] = upper[1] = curvature
                return solver(**dict(kwargs, lower_bounds=lower, upper_bounds=upper))
            return solve

        try:
            with ExitStack() as stack:
                for name in ("solve_weighted_projection", "solve_prioritized_projection"):
                    stack.enter_context(patch.object(fsm, name, lock(getattr(fsm, name))))
                result = super().filter(nominal_control, ego, obstacles, road)
            if abs(result.control.curvature - curvature) > self.config.constraint_tolerance:
                raise RuntimeError("A rear-only row changed the locked curvature")
            return replace(
                result, control=replace(result.control, curvature=curvature),
                qp_solve_count=primary.qp_solve_count + result.qp_solve_count,
            )
        finally:
            self._primary_pass = False

    def _build_barriers(self, ego, obstacles, road):
        barriers = super()._build_barriers(ego, obstacles, road)
        if not getattr(self, "_primary_pass", False):
            return barriers
        grouped = self._group_rear_only_barriers(ego, obstacles, road, barriers)
        retained = [row for row in grouped if row.constraint.kind != "rear"]
        self._removed_rows = len(grouped) - len(retained)
        return retained

    def _road_constraints_are_feasible(self, road_barriers):
        # This independent road-recovery test uses the full input box in
        # both passes; it is not a steering command.
        if self.locked_curvature is None:
            return super()._road_constraints_are_feasible(road_barriers)
        with patch.object(fsm, "solve_weighted_projection", self._unlocked_projection):
            return super()._road_constraints_are_feasible(road_barriers)

    def _guard_action(self, legacy, raw_barriers):
        if self.locked_curvature is not None:
            # Emergency candidates can bypass the main QP; constrain that
            # candidate before, never after, the final action safety check.
            legacy = replace(legacy, control=replace(legacy.control, curvature=self.locked_curvature))
        return super()._guard_action(legacy, raw_barriers)

    _unlocked_projection = staticmethod(fsm.solve_weighted_projection)


class NoRearEscapeReference(fsm.FSMHOCBF):
    """Keep FSM transitions and recovery, remove left/right reference bias."""

    def __init__(self, config):
        if config.fsm_front_escape_enabled:
            raise ValueError("This ablation expects only rear-triggered escape states")
        super().__init__(config)

    def _reference_for_state(self, state, nominal, ego, road, assessment=None):
        if state in (fsm.FSMState.ESCAPE_LEFT, fsm.FSMState.ESCAPE_RIGHT):
            return nominal
        return super()._reference_for_state(state, nominal, ego, road, assessment)


class LongitudinalRearPlugin(FSMHOCBFPlugin):
    name = "hocbf_qp_longitudinal_rear_no_fsm"

    def _make_filter(self, config):
        if not config.fsm_nonrear_action_guard or config.fsm_prioritize_nonrear_safety:
            raise ValueError("Longitudinal ablation expects the frozen action-guard profile")
        return LongitudinalRearNoFSM(config)


class NoRearEscapeReferencePlugin(FSMHOCBFPlugin):
    name = "fsm_hocbf_qp_no_escape_reference"

    def _make_filter(self, config):
        return NoRearEscapeReference(config)
