import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from src.agents.baselines import BASELINES, make_baseline
from src.envs.record import FASTER, IDLE, SLOWER
from tests.helpers import scene

OBS = np.zeros(25, dtype=np.float32)


def fake_env(road, ego):
    return SimpleNamespace(unwrapped=SimpleNamespace(road=road, vehicle=ego))


def test_names():
    assert BASELINES == ("random", "idle", "slower", "ttc_rule")


def test_constant_policies(cfg):
    env = fake_env(*scene())
    assert make_baseline("idle", cfg)(OBS, env) == IDLE
    assert make_baseline("slower", cfg)(OBS, env) == SLOWER


def test_random_is_seeded_and_covers_all_actions(cfg):
    env = fake_env(*scene())
    p, q = make_baseline("random", cfg, seed=3), make_baseline("random", cfg, seed=3)
    draws = [p(OBS, env) for _ in range(200)]
    assert draws == [q(OBS, env) for _ in range(200)]
    assert set(draws) == {0, 1, 2, 3, 4}


def test_random_baseline_is_reseeded_per_episode(cfg):
    env = fake_env(*scene())
    p, q = make_baseline("random", cfg, seed=3), make_baseline("random", cfg, seed=3)
    for _ in range(7):
        p(OBS, env)
    p.reset(11)
    q.reset(11)
    assert [p(OBS, env) for _ in range(50)] == [q(OBS, env) for _ in range(50)]
    p.reset(11)
    q.reset(12)
    assert [p(OBS, env) for _ in range(50)] != [q(OBS, env) for _ in range(50)]


@pytest.mark.parametrize("front_x,expected", [(115.0, SLOWER), (140.0, IDLE), (170.0, FASTER)])
def test_ttc_rule(cfg, front_x, expected):
    road, ego = scene(ego_x=100, ego_v=30, ego_lane=1, others=[(front_x, 20, 1)])
    assert make_baseline("ttc_rule", cfg)(OBS, fake_env(road, ego)) == expected


def test_ttc_rule_speeds_up_on_an_empty_road(cfg):
    assert make_baseline("ttc_rule", cfg)(OBS, fake_env(*scene())) == FASTER


@pytest.mark.parametrize("front_x,expected", [(120.0, SLOWER), (140.0, IDLE), (165.0, FASTER)])
def test_ttc_rule_keeps_a_time_headway_when_ttc_is_infinite(cfg, front_x, expected):
    thw_cfg = dataclasses.replace(cfg, shield=dataclasses.replace(cfg.shield, thw_faster=2.0, thw_emergency=1.0))
    road, ego = scene(ego_x=100, ego_v=25, ego_lane=1, others=[(front_x, 25, 1)])
    assert make_baseline("ttc_rule", thw_cfg)(OBS, fake_env(road, ego)) == expected
    assert make_baseline("ttc_rule", cfg)(OBS, fake_env(road, ego)) == FASTER


def test_unknown_name_raises(cfg):
    with pytest.raises(ValueError):
        make_baseline("fastest", cfg)
