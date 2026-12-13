import dataclasses
import math

import numpy as np
import pytest

from src.envs import make_env as me
from src.envs.make_env import EnvSpec, crash_partner_position, env_spec_for_run, make_env
from src.envs.record import FASTER, IDLE, LANE_LEFT, LANE_RIGHT, StepRecord
from src.envs.rewards import reward_value
from src.config import RunSpec
from tests.helpers import scene

EMPTY = {"vehicles_count": 0, "initial_lane_id": 1}


def test_obs_is_flat_float32(tiny_cfg):
    env = make_env(EnvSpec("medium", "default", False), tiny_cfg)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (25,) and obs.dtype == np.float32
    assert env.observation_space.shape == (25,)
    assert env.action_space.n == 5


def test_default_reward_passes_through_and_record_is_filled(tiny_cfg):
    env = make_env(EnvSpec("medium", "default", False), tiny_cfg, overrides=EMPTY)
    env.reset(seed=0)
    _, reward, terminated, truncated, info = env.step(IDLE)
    r = info["record"]
    assert isinstance(r, StepRecord)
    assert reward == r.env_reward
    assert (r.t, r.proposed_action, r.executed_action, r.shield_reason) == (1, IDLE, IDLE, "")
    assert r.dx == pytest.approx(25.0, abs=0.5)
    assert r.front_ttc == math.inf and r.front_gap == math.inf
    assert not terminated and not truncated


def test_action_flags(tiny_cfg):
    env = make_env(EnvSpec("medium", "default", False), tiny_cfg, overrides=EMPTY)
    env.reset(seed=0)
    r = env.step(LANE_RIGHT)[4]["record"]
    assert r.lane_changed and r.target_lane == 2 and not r.speed_changed
    r = env.step(FASTER)[4]["record"]
    assert r.speed_changed and r.target_speed == 30.0 and not r.lane_changed
    r = env.step(IDLE)[4]["record"]
    assert not r.lane_changed and not r.speed_changed


def test_weighted_reward_is_computed_from_the_record(tiny_cfg):
    env = make_env(EnvSpec("medium", "B", False), tiny_cfg)
    env.reset(seed=3)
    _, reward, _, _, info = env.step(IDLE)
    assert reward == pytest.approx(reward_value(tiny_cfg.rewards["B"], info["record"], tiny_cfg.ttc_threshold))
    assert math.isfinite(reward)


def test_same_seed_and_actions_give_identical_trajectories(tiny_cfg):
    def rollout():
        env = make_env(EnvSpec("medium", "C", True), tiny_cfg)
        obs, _ = env.reset(seed=7)
        out = [obs]
        for a in (3, 0, 1, 2, 4, 1):
            obs, reward, term, trunc, info = env.step(a)
            out.append((obs, reward, dataclasses.astuple(info["record"])))
            if term or trunc:
                break
        return out
    a, b = rollout(), rollout()
    assert len(a) == len(b)
    assert np.array_equal(a[0], b[0])
    for (o1, r1, s1), (o2, r2, s2) in zip(a[1:], b[1:]):
        assert np.array_equal(o1, o2) and r1 == r2 and s1 == s2


def test_shield_replaces_action_and_penalty_applies(tiny_cfg, monkeypatch):
    monkeypatch.setattr(me, "apply_shield", lambda road, ego, action, cfg: (IDLE, "lane_change_blocked"))
    env = make_env(EnvSpec("medium", "default", True, penalty=0.1), tiny_cfg, overrides=EMPTY)
    env.reset(seed=0)
    _, reward, _, _, info = env.step(LANE_LEFT)
    r = info["record"]
    assert (r.proposed_action, r.executed_action, r.shield_reason) == (LANE_LEFT, IDLE, "lane_change_blocked")
    assert r.target_lane == 1 and not r.lane_changed
    assert reward == pytest.approx(r.env_reward - 0.1)


def test_mixed_density_samples_levels_reproducibly(tiny_cfg):
    def levels(seed):
        env = make_env(EnvSpec("mixed", "default", False), tiny_cfg)
        out = []
        env.reset(seed=seed)
        for _ in range(12):
            out.append(env.current_density)
            assert env.unwrapped.config["vehicles_density"] == tiny_cfg.densities[env.current_density]["vehicles_density"]
            env.reset()
        return out
    a = levels(5)
    assert a == levels(5)
    assert len(set(a)) >= 2 and set(a) <= {"low", "medium", "high"}


def test_first_vehicles_are_identical_regardless_of_vehicle_count(tiny_cfg):
    def first_states(count):
        env = make_env(EnvSpec("medium", "default", False), tiny_cfg, overrides={"vehicles_count": count})
        env.reset(seed=11)
        return np.array([[*v.position, v.speed] for v in env.unwrapped.road.vehicles[:7]])
    assert np.allclose(first_states(6), first_states(12))


def test_env_spec_for_run(tiny_cfg):
    run = RunSpec("ppo", "default", "medium", "shield_pen", "default", "kinematics", 0)
    assert env_spec_for_run(run, tiny_cfg) == EnvSpec("medium", "default", True, "kinematics", 0.1)
    run = dataclasses.replace(run, shield_train="shield")
    assert env_spec_for_run(run, tiny_cfg).penalty == 0.0


@pytest.mark.parametrize("other,expected", [
    ((130, 20, 1), "front"), ((70, 30, 1), "rear"), ((101, 25, 2), "side"),
    # after a crash highway-env pushes the two cars exactly LENGTH (5 m) apart: same lane is still front / rear
    ((105 - 1e-13, 25, 1), "front"), ((95 + 1e-13, 25, 1), "rear"),
    ((107, 25, 2), "side"),   # next lane, not overlapping sideways: side even though it is ahead by more than LENGTH
])
def test_crash_partner_position(other, expected):
    road, ego = scene(ego_x=100, ego_v=25, ego_lane=1, others=[other])
    assert crash_partner_position(road, ego) == ""
    ego.crashed = road.vehicles[1].crashed = True
    assert crash_partner_position(road, ego) == expected
