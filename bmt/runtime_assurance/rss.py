"""Fixed-distance RSS switching baseline for the MetaDrive experiment.

RSS distances follow Shalev-Shwartz et al. (arXiv:1708.06374, sec. 3).
The switching controller uses a local road frame and continuous controls;
it is not a reproduction of ARSS or of the full RSS proper-response model.
"""

from dataclasses import asdict, dataclass
import math

import numpy as np

from bmt.runtime_assurance.cbf2d import _projected_half_extents
from bmt.runtime_assurance.metadrive_plugin import MetaDriveCBFPlugin
from bmt.runtime_assurance.types import Control2D, FilterResult


@dataclass(frozen=True)
class RSSParameters:
    response_time: float = 0.3
    longitudinal_acceleration: float = 3.0
    follower_braking: float = 3.0
    leader_braking: float = 6.0
    lateral_acceleration: float = 0.5
    lateral_braking: float = 1.0
    lateral_margin: float = 0.25
    longitudinal_margin: float = 0.75
    lateral_shift: float = 2.0
    avoidance_lateral_speed: float = 0.8
    heading_gain: float = 1.5

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in asdict(self).values()):
            raise ValueError("RSS parameters must be finite and positive")

    def longitudinal_distance(self, follower_speed, leader_speed):
        rho, a = self.response_time, self.longitudinal_acceleration
        follower_speed, leader_speed = max(follower_speed, 0.0), max(leader_speed, 0.0)
        return self.longitudinal_margin + max(
            0.0, follower_speed * rho + 0.5 * a * rho ** 2
            + (follower_speed + a * rho) ** 2 / (2 * self.follower_braking)
            - leader_speed ** 2 / (2 * self.leader_braking),
        )

    def _lateral_travel(self, inward_speed):
        rho, a = self.response_time, self.lateral_acceleration
        after_response = inward_speed + a * rho
        return rho * (inward_speed + after_response) / 2 + (
            after_response * abs(after_response) / (2 * self.lateral_braking)
        )

    def lateral_distance(self, ego_inward_speed, other_inward_speed):
        return self.lateral_margin + max(
            0.0, self._lateral_travel(ego_inward_speed) + self._lateral_travel(other_inward_speed),
        )


class RSSSwitchingFilter:
    def __init__(self, config, rss):
        self.config = config
        self.rss = rss

    def filter(self, nominal_control, ego, obstacles, road):
        t, n = road.tangent, road.left_normal
        ego_s, ego_d = float(ego.velocity @ t), float(ego.velocity @ n)
        ego_x, ego_y = _projected_half_extents(ego, t, n)
        left_room = None if road.left_clearance is None else road.left_clearance - ego_y
        right_room = None if road.right_clearance is None else road.right_clearance - ego_y
        rooms = {1: left_room, -1: right_room}
        road_hazards = {
            side for side, room in rooms.items() if room is not None and self.config.enforce_road_barriers
            and room < self.config.road_margin + max(0.0, self.rss._lateral_travel(side * ego_d))
        }

        front_risk = False
        side_hazards = set()
        traffic = []
        for other in obstacles:
            relative = other.position - ego.position
            if np.linalg.norm(relative) > self.config.sensor_range:
                continue
            dx, dy = float(relative @ t), float(relative @ n)
            other_x, other_y = _projected_half_extents(other, t, n)
            other_s, other_d = float(other.velocity @ t), float(other.velocity @ n)
            lon_gap = abs(dx) - ego_x - other_x
            lat_extent = ego_y + other_y
            side = 1 if dy >= 0.0 else -1
            if dx >= 0.0:
                lon_safe = self.rss.longitudinal_distance(ego_s, other_s)
                if other_s < 0.0:
                    # Conservative local extension for oncoming traffic.
                    lon_safe += self.rss.longitudinal_distance(-other_s, 0.0) - self.rss.longitudinal_margin
            else:
                lon_safe = self.rss.longitudinal_distance(other_s, ego_s)
            traffic.append((dy, lat_extent, lon_gap, lon_safe))
            lat_safe = self.rss.lateral_distance(side * ego_d, -side * other_d)
            if lon_gap >= lon_safe or abs(dy) - lat_extent >= lat_safe:
                continue
            # A threat directly ahead calls for longitudinal braking. For
            # traffic offset to the side, use the lateral switching rule.
            if dx >= 0.0 and abs(dy) < 0.5 * lat_extent:
                front_risk = True
            elif abs(dy) >= 0.5 * lat_extent:
                side_hazards.add(side)

        hazards = side_hazards | road_hazards
        if not front_risk and not hazards:
            control, mode = nominal_control, "rss_nominal"
        else:
            control = self._backup(nominal_control, ego, road, front_risk, hazards, rooms, traffic)
            mode = "rss_brake" if control.acceleration < nominal_control.acceleration else "rss_lateral"

        return FilterResult(
            control=control, nominal_control=nominal_control, mode=mode,
            intervened=bool(np.max(np.abs(control.as_array() - nominal_control.as_array()))
                            > self.config.intervention_tolerance),
            # This switching controller does not solve a constrained QP.
            hard_feasible=True, max_constraint_violation=0.0, preview_score=0.0,
        )

    def _backup(self, nominal, ego, road, front_risk, hazards, rooms, traffic):
        target_lateral_velocity = None
        if len(hazards) == 1:
            direction = -next(iter(hazards))
            room = rooms[direction]
            target = direction * self.rss.lateral_shift
            # Verify the entire lateral corridor against front and rear
            # vehicles before selecting an escape side, not just its endpoint.
            corridor_low, corridor_high = sorted((0.0, target))
            clear = all(
                direction * dy <= 0.0 or lon_gap >= lon_safe
                or max(corridor_low - dy, dy - corridor_high, 0.0) >= extent + self.rss.lateral_margin
                for dy, extent, lon_gap, lon_safe in traffic
            )
            if room is not None and room >= abs(target) + self.config.road_margin and clear:
                target_lateral_velocity = direction * self.rss.avoidance_lateral_speed

        brake = front_risk or (hazards and target_lateral_velocity is None)
        acceleration = (
            max(self.config.min_acceleration, min(nominal.acceleration, -self.rss.follower_braking))
            if brake else nominal.acceleration
        )
        curvature = nominal.curvature
        if hazards:
            target_yaw_error = math.atan2(target_lateral_velocity or 0.0, max(ego.speed, 1.0))
            error = road.heading + target_yaw_error - ego.heading
            yaw_correction = self.rss.heading_gain * math.atan2(math.sin(error), math.cos(error))
            curvature = float(np.clip(
                yaw_correction / max(ego.speed, 1.0), -self.config.max_curvature, self.config.max_curvature,
            ))
        return Control2D(acceleration, curvature)


class RSSPlugin(MetaDriveCBFPlugin):
    name = "rss_rta"

    def __init__(self, config, rss):
        self.rss = rss
        super().__init__(config)

    def _make_filter(self, config):
        return RSSSwitchingFilter(config, self.rss)

    def describe(self):
        # The shared CBFConfig is only a transport/action adapter in this arm.
        keys = ("dt", "sensor_range", "road_use_side_detector", "include_vulnerable_road_users",
                "enforce_road_barriers", "road_margin", "min_acceleration", "max_acceleration",
                "max_curvature", "intervention_tolerance")
        return {"name": self.name, "config": asdict(self.rss),
                "adapter": {key: getattr(self.config, key) for key in keys}}
