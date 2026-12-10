from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bmt.runtime_assurance.fsm import FSMHOCBF
from bmt.runtime_assurance.rear_ablation import NoRearFSMHOCBF
from bmt.runtime_assurance.rss import RSSParameters, RSSSwitchingFilter
from bmt.runtime_assurance.types import CBFConfig, Control2D, RoadGeometry, VehicleState2D


CONFIG = CBFConfig(activation_require_current_lateral_overlap=True)
ROAD = RoadGeometry(heading=0.0, left_clearance=8.0, right_clearance=8.0)
NOMINAL = Control2D(acceleration=1.0, curvature=0.0)


def car(name, s, d, speed, lateral_speed=0.0):
    return VehicleState2D(name, np.array([s, d]), np.array([speed, lateral_speed]),
                          np.zeros(2), 0.0, 4.0, 2.0)


def test_ablation_removes_the_following_barrier_and_its_escape_trigger():
    ego, rear = car("ego", 0, 0, 10), car("rear", -7, 0, 18)
    full = FSMHOCBF(CONFIG).filter(NOMINAL, ego, [rear], ROAD)
    ablated = NoRearFSMHOCBF(CONFIG).filter(NOMINAL, ego, [rear], ROAD)
    assert full.transition_reason.startswith("rear_threat")
    assert full.active_obstacle_count == 1
    assert ablated.mode == "nominal"
    assert ablated.control == NOMINAL
    assert ablated.active_obstacle_count == 0
    assert any(b.kind == "road" for b in ablated.diagnostics)


def test_ablation_keeps_front_and_offset_cut_in_constraints():
    ego, front = car("ego", 0, 0, 10), car("front", 7, 0, 2)
    full = FSMHOCBF(CONFIG).filter(NOMINAL, ego, [front], ROAD)
    no_rear = NoRearFSMHOCBF(CONFIG)
    assert full.to_telemetry() == no_rear.filter(NOMINAL, ego, [front], ROAD).to_telemetry()
    cut_in = car("cut_in", -3, 3.05, 10, -4)
    assert no_rear._current_active_obstacles(ego, [cut_in], ROAD) == [cut_in]
    assessment = no_rear._assess_threats(ego, [cut_in], [cut_in], ROAD, NOMINAL)
    assert not assessment.rear_threat
    assert assessment.left_margin < assessment.right_margin


def test_rss_distance_accounts_for_relative_speed():
    rss = RSSParameters()
    stopping_distance = 10 * 0.3 + 0.5 * 3 * 0.3**2 + (10 + 3 * 0.3)**2 / (2 * 3)
    assert rss.longitudinal_distance(10, 0) == pytest.approx(stopping_distance + 0.75)
    assert rss.longitudinal_distance(10, 10) < rss.longitudinal_distance(10, 0)
    assert rss.lateral_distance(1, 1) > rss.lateral_distance(0, 0)
    assert rss.lateral_distance(-2, -2) == pytest.approx(rss.lateral_margin)


def test_rss_passthrough_front_braking_and_lateral_avoidance():
    rss = RSSSwitchingFilter(CONFIG, RSSParameters())
    ego = car("ego", 0, 0, 10)
    assert rss.filter(NOMINAL, ego, [], ROAD).control == NOMINAL
    assert rss.filter(NOMINAL, ego, [car("rear", -7, 0, 18)], ROAD).control == NOMINAL
    front = rss.filter(NOMINAL, ego, [car("front", 10, 0, 3)], ROAD)
    assert front.control.acceleration == -rss.rss.follower_braking
    assert front.mode == "rss_brake"
    left = car("left", 0, 2.1, 10)
    outward = rss.filter(NOMINAL, ego, [left], ROAD)
    assert outward.control.curvature < 0
    right_rear = car("right_rear", -8, -3, 15)
    blocked = rss.filter(NOMINAL, ego, [left, right_rear], ROAD)
    assert blocked.control.acceleration < 0
    assert blocked.control.curvature == 0


def test_factory_uses_identical_adapter_and_roundtrips_as_single_plugin():
    from eval_td3_policy_rta import build_rta_plugin

    root = Path(__file__).resolve().parents[1]
    config = str(root / "cfgs/rta_fsm_hocbf_default.json")
    full = build_rta_plugin("fsm_hocbf_qp", config)
    ablated = build_rta_plugin("fsm_hocbf_qp_no_rear", config)
    rss = build_rta_plugin("rss_rta", None, adapter_config_path=config)
    assert full.config == ablated.config == rss.config
    assert type(full.filter) is FSMHOCBF
    assert isinstance(ablated.filter, NoRearFSMHOCBF)
    ego = SimpleNamespace(name="ego", velocity=np.array([10, 0]), position=np.zeros(2), heading_theta=0,
                          LENGTH=4.0, WIDTH=2.0, dist_to_left_side=9.0, dist_to_right_side=9.0)
    env = SimpleNamespace(agent=ego)
    rss.reset(env)
    output, info = rss.filter_action(env, [0.1, 0.5])
    assert output == pytest.approx([0.1, 0.5])
    assert not info["rta_intervened"]
    assert rss.describe()["name"] == "rss_rta"
