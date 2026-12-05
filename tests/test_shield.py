import math

import pytest

from src.envs.record import FASTER, IDLE, LANE_LEFT, LANE_RIGHT, SLOWER
from src.envs.shield import ShieldConfig, ShieldInputs, apply_shield, shield_decision, shield_inputs
from src.envs.ttc import NO_NEIGHBOR, Neighbor
from tests.helpers import scene

S0 = ShieldConfig("S0", 2.0, 1.0, 10.0)
S1 = ShieldConfig("S1", 2.0, 1.0, 10.0)
S0H = ShieldConfig("S0", 2.0, 1.0, 10.0, thw_faster=2.0, thw_emergency=1.0)
S1H = ShieldConfig("S1", 2.0, 1.0, 10.0, thw_faster=2.0, thw_emergency=1.0)
CLEAR = NO_NEIGHBOR


def near(ttc=math.inf, gap=50.0):
    return Neighbor(gap=gap, closing_speed=0.0 if ttc == math.inf else gap / max(ttc, 1e-9), ttc=ttc)


def decide(action, front=CLEAR, tf=CLEAR, tr=CLEAR, cfg=S0, headway=math.inf):
    return shield_decision(ShieldInputs(action, front, tf, tr, headway), cfg)


def test_safe_actions_pass_unchanged():
    assert decide(LANE_LEFT) == (LANE_LEFT, "")
    assert decide(FASTER) == (FASTER, "")
    assert decide(IDLE) == (IDLE, "")


@pytest.mark.parametrize("tf,tr", [
    (near(ttc=1.5), CLEAR),
    (CLEAR, near(ttc=1.5)),
    (near(gap=5.0), CLEAR),
    (CLEAR, near(gap=-3.0)),
])
def test_unsafe_lane_change_becomes_idle(tf, tr):
    assert decide(LANE_RIGHT, tf=tf, tr=tr) == (IDLE, "lane_change_blocked")


def test_faster_blocked_when_front_ttc_below_threshold():
    assert decide(FASTER, front=near(ttc=1.5)) == (IDLE, "faster_blocked")


def test_emergency_brake():
    assert decide(IDLE, front=near(ttc=0.8)) == (SLOWER, "emergency_brake")
    assert decide(SLOWER, front=near(ttc=0.8)) == (SLOWER, "")


def test_s0_emergency_overrides_a_safe_lane_change_but_s1_lets_it_through():
    assert decide(LANE_LEFT, front=near(ttc=0.8), cfg=S0) == (SLOWER, "emergency_brake")
    assert decide(LANE_LEFT, front=near(ttc=0.8), cfg=S1) == (LANE_LEFT, "")
    assert decide(LANE_LEFT, front=near(ttc=0.8), tf=near(ttc=1.5), cfg=S1) == (SLOWER, "emergency_brake")


def test_lane_change_at_road_edge_is_not_an_intervention():
    assert shield_decision(ShieldInputs(LANE_RIGHT, CLEAR, None, None, math.inf), S0) == (LANE_RIGHT, "")


def test_inputs_from_a_scene():
    road, ego = scene(ego_x=100, ego_v=25, ego_lane=1, others=[(102, 25, 2), (130, 15, 1)])
    inp = shield_inputs(road, ego, LANE_RIGHT)
    assert inp.target_front.gap == pytest.approx(-3.0)
    assert inp.front.ttc == pytest.approx(2.5)
    assert apply_shield(road, ego, LANE_RIGHT, S0) == (IDLE, "lane_change_blocked")
    road, ego = scene(ego_lane=3)
    assert shield_inputs(road, ego, LANE_RIGHT).target_front is None
    assert shield_inputs(road, ego, IDLE).target_front is None


def test_headway_is_ignored_when_its_thresholds_are_zero():
    assert decide(FASTER, headway=0.0) == (FASTER, "")
    assert decide(IDLE, headway=0.0) == (IDLE, "")


def test_faster_blocked_when_headway_below_threshold():
    assert decide(FASTER, headway=1.5, cfg=S0H) == (IDLE, "faster_blocked")
    assert decide(FASTER, headway=2.5, cfg=S0H) == (FASTER, "")


def test_headway_emergency_brake():
    assert decide(IDLE, headway=0.8, cfg=S0H) == (SLOWER, "emergency_brake")
    assert decide(FASTER, headway=0.8, cfg=S0H) == (SLOWER, "emergency_brake")
    assert decide(SLOWER, headway=0.8, cfg=S0H) == (SLOWER, "")


@pytest.mark.parametrize("cfg", [S0H, S1H])
def test_headway_brake_never_overrides_a_safe_lane_change(cfg):
    assert decide(LANE_LEFT, headway=0.5, cfg=cfg) == (LANE_LEFT, "")
    assert decide(LANE_LEFT, tf=near(ttc=1.5), headway=0.5, cfg=cfg) == (SLOWER, "emergency_brake")


def test_headway_brake_applies_to_a_lane_change_at_the_road_edge():
    assert shield_decision(ShieldInputs(LANE_RIGHT, CLEAR, None, None, 0.5), S0H) == (SLOWER, "emergency_brake")


def test_inputs_carry_the_time_headway_to_the_front_vehicle():
    road, ego = scene(ego_x=100, ego_v=25, ego_lane=1, others=[(130, 15, 1)])
    assert shield_inputs(road, ego, IDLE).headway == pytest.approx(1.0)
    assert shield_inputs(road, ego, LANE_LEFT).headway == pytest.approx(1.0)
    assert shield_inputs(*scene(), FASTER).headway == math.inf
