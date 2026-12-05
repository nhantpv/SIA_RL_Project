import math

import pytest

from src.envs.record import FASTER, IDLE, LANE_LEFT, LANE_RIGHT, SLOWER
from src.envs.shield import ShieldConfig, ShieldInputs, apply_shield, shield_decision, shield_inputs
from src.envs.ttc import NO_NEIGHBOR, Neighbor
from tests.helpers import scene

S0 = ShieldConfig("S0", 2.0, 1.0, 10.0)
S1 = ShieldConfig("S1", 2.0, 1.0, 10.0)
CLEAR = NO_NEIGHBOR


def near(ttc=math.inf, gap=50.0):
    return Neighbor(gap=gap, closing_speed=0.0 if ttc == math.inf else gap / max(ttc, 1e-9), ttc=ttc)


def decide(action, front=CLEAR, tf=CLEAR, tr=CLEAR, cfg=S0):
    return shield_decision(ShieldInputs(action, front, tf, tr), cfg)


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
    assert shield_decision(ShieldInputs(LANE_RIGHT, CLEAR, None, None), S0) == (LANE_RIGHT, "")


def test_inputs_from_a_scene():
    road, ego = scene(ego_x=100, ego_v=25, ego_lane=1, others=[(102, 25, 2), (130, 15, 1)])
    inp = shield_inputs(road, ego, LANE_RIGHT)
    assert inp.target_front.gap == pytest.approx(-3.0)
    assert inp.front.ttc == pytest.approx(2.5)
    assert apply_shield(road, ego, LANE_RIGHT, S0) == (IDLE, "lane_change_blocked")
    road, ego = scene(ego_lane=3)
    assert shield_inputs(road, ego, LANE_RIGHT).target_front is None
    assert shield_inputs(road, ego, IDLE).target_front is None
