"""Ablate only the maneuver supervisor; preserve the frozen safety filter."""

from bmt.runtime_assurance.adaptive_plugin import FSMHOCBFPlugin
from bmt.runtime_assurance.fsm import FSMDecision, FSMHOCBF, FSMState, ThreatAssessment
from bmt.runtime_assurance.types import CBFConfig


class _NominalReference:
    """Stateless adapter: no threat-driven choice, dwell, or heading recovery."""

    state = FSMState.NOMINAL

    def reset(self) -> None:
        pass

    def update(self, assessment: ThreatAssessment, nominal_curvature: float) -> FSMDecision:
        # Margins remain diagnostics only. Neither controls the QP reference.
        return FSMDecision(
            state=self.state, previous_state=self.state, transitioned=False,
            reason="maneuver_supervisor_disabled", state_age_steps=0,
            left_margin=assessment.left_margin, right_margin=assessment.right_margin,
        )


class NoFSMHOCBF(FSMHOCBF):
    """Nominal TD3 reference, with the same independent road recovery and guard."""

    def __init__(self, config: CBFConfig):
        super().__init__(config)
        self.supervisor = _NominalReference()


class NoFSMHOCBFPlugin(FSMHOCBFPlugin):
    name = "hocbf_qp_no_fsm"

    def _make_filter(self, config: CBFConfig) -> NoFSMHOCBF:
        return NoFSMHOCBF(config)
