"""Remove rear-end protection without changing the default FSM-HOCBF."""

from bmt.runtime_assurance.fsm import FSMHOCBF
from bmt.runtime_assurance.metadrive_plugin import MetaDriveCBFPlugin


class NoRearFSMHOCBF(FSMHOCBF):
    @staticmethod
    def _following_direction(ego, obstacle, road):
        return (
            obstacle.kind == "vehicle"
            and (obstacle.position - ego.position) @ road.tangent < 0.0
            and obstacle.heading_vector @ ego.heading_vector >= 2.0 ** -0.5
        )

    def _current_active_obstacles(self, ego, obstacles, road):
        # Remove a following car from the QP only while its footprint overlaps
        # the ego's current lateral corridor. Preserve offset cut-in barriers.
        active = super()._current_active_obstacles(ego, obstacles, road)
        return [o for o in active if not (
            self._following_direction(ego, o, road)
            and self._current_lateral_overlap(ego, o, road)
        )]

    def _assess_threats(self, ego, active_obstacles, sensor_obstacles, road, nominal_control):
        # A closing same-direction vehicle must not independently request a
        # rear escape, but is still seen by the normal side clearance check.
        threats = [o for o in active_obstacles if not self._following_direction(ego, o, road)]
        return super()._assess_threats(ego, threats, sensor_obstacles, road, nominal_control)


class NoRearFSMHOCBFPlugin(MetaDriveCBFPlugin):
    name = "fsm_hocbf_qp_no_rear"

    def _make_filter(self, config):
        return NoRearFSMHOCBF(config)
