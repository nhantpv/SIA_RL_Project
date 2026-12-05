import math

import numpy as np
from highway_env.road.road import Road, RoadNetwork
from highway_env.vehicle.controller import MDPVehicle

from src.envs.record import StepRecord


def lane_index(road, lane_id):
    _from = next(iter(road.network.graph))
    _to = next(iter(road.network.graph[_from]))
    return (_from, _to, lane_id)


def scene(ego_x=100.0, ego_v=25.0, ego_lane=1, others=()):
    """Build a 4-lane straight road. others: iterable of (x, speed, lane_id). Returns (road, ego)."""
    road = Road(network=RoadNetwork.straight_road_network(4, speed_limit=30),
                np_random=np.random.RandomState(0))

    def make(x, v, lid):
        lane = road.network.get_lane(lane_index(road, lid))
        return MDPVehicle(road, lane.position(x, 0), lane.heading_at(x), v)

    ego = make(ego_x, ego_v, ego_lane)
    road.vehicles.append(ego)
    for x, v, lid in others:
        road.vehicles.append(make(x, v, lid))
    return road, ego


def rec(**kw):
    base = dict(t=0, x=0.0, dx=25.0, speed=25.0, v_long=25.0, lane=1, target_lane=1,
                target_speed=25.0, crashed=False, front_gap=math.inf, front_ttc=math.inf,
                proposed_action=1, executed_action=1, shield_reason="", lane_changed=False,
                speed_changed=False, env_reward=0.8, crash_partner="")
    return StepRecord(**{**base, **kw})
