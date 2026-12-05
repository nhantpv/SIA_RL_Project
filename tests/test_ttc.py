import math

import pytest

from src.envs.ttc import front_neighbor, lane_neighbors, time_headway, ttc_from_gap
from tests.helpers import lane_index, scene


def test_ttc_from_gap():
    assert ttc_from_gap(20.0, 5.0) == 4.0
    assert ttc_from_gap(20.0, 0.0) == math.inf
    assert ttc_from_gap(20.0, -3.0) == math.inf
    assert ttc_from_gap(-1.0, 5.0) == 0.0


def test_time_headway():
    assert time_headway(25.0, 25.0) == pytest.approx(1.0)
    assert time_headway(math.inf, 25.0) == math.inf
    assert time_headway(-3.0, 25.0) == 0.0


def test_front_and_rear_in_ego_lane():
    road, ego = scene(ego_x=100, ego_v=30, ego_lane=1, others=[(125, 20, 1), (80, 35, 1)])
    front, rear = lane_neighbors(road, ego, ego.lane_index)
    assert (front.gap, front.closing_speed, front.ttc) == pytest.approx((20.0, 10.0, 2.0))
    assert (rear.gap, rear.closing_speed, rear.ttc) == pytest.approx((15.0, 5.0, 3.0))


def test_empty_lane_has_no_neighbor():
    road, ego = scene(others=[(125, 20, 2)])
    front, rear = lane_neighbors(road, ego, ego.lane_index)
    assert front.gap == math.inf and front.ttc == math.inf
    assert rear.gap == math.inf and rear.ttc == math.inf


def test_vehicle_alongside_in_other_lane_has_negative_gap():
    road, ego = scene(ego_x=100, ego_v=25, ego_lane=1, others=[(102, 25, 2)])
    front, _ = lane_neighbors(road, ego, lane_index(road, 2))
    assert front.gap == pytest.approx(-3.0)
    assert front.ttc == math.inf


def test_front_neighbor_takes_the_more_dangerous_lane_during_a_lane_change():
    road, ego = scene(ego_x=100, ego_v=30, ego_lane=1, others=[(160, 20, 1), (125, 20, 2)])
    assert front_neighbor(road, ego).ttc == pytest.approx(5.5)
    ego.target_lane_index = lane_index(road, 2)
    assert front_neighbor(road, ego).ttc == pytest.approx(2.0)
