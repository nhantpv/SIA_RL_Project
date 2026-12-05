import pytest

from src.envs.rewards import RewardSpec, reward_range, reward_terms, reward_value, sanity_row
from tests.helpers import rec

B_W = {"speed": 0.3, "collision": -5.0, "ttc": -0.5, "lane_change": -0.1}
B = RewardSpec("B", "weighted", B_W, "affine01")
A = RewardSpec("A", "weighted", {"speed": 1.0, "progress": 0.5, "collision": -1.0}, "affine01")
DEFAULT = RewardSpec("default", "env", {}, "none")
ENV_BASE = {"collision_reward": -1, "high_speed_reward": 0.4, "right_lane_reward": 0.1}


def test_terms():
    t = reward_terms(rec(v_long=25.0, dx=25.0, front_ttc=1.0, lane_changed=True), 2.0)
    assert t == pytest.approx({"speed": 0.5, "progress": 25 / 30, "collision": 0.0,
                               "ttc": 0.5, "lane_change": 1.0, "speed_change": 0.0})
    assert reward_terms(rec(v_long=35.0), 2.0)["speed"] == 1.0
    assert reward_terms(rec(v_long=15.0), 2.0)["speed"] == 0.0
    assert reward_terms(rec(front_ttc=2.0), 2.0)["ttc"] == 0.0
    assert reward_terms(rec(front_ttc=0.0), 2.0)["ttc"] == 1.0
    assert reward_terms(rec(crashed=True), 2.0)["collision"] == 1.0
    assert reward_terms(rec(speed_changed=True), 2.0)["speed_change"] == 1.0


def test_range_and_affine01_values_for_B():
    assert reward_range(B) == pytest.approx((-5.6, 0.3))
    assert reward_value(B, rec(v_long=20.0), 2.0) == pytest.approx(5.6 / 5.9)
    assert reward_value(B, rec(v_long=20.0, front_ttc=0.0, lane_changed=True), 2.0) == pytest.approx(5.0 / 5.9)
    assert reward_value(B, rec(v_long=30.0), 2.0) == pytest.approx(1.0)


def test_scale_and_none_modes_add_no_constant():
    scaled = RewardSpec("B_scale", "weighted", B_W, "scale")
    raw = RewardSpec("B_raw", "weighted", B_W, "none")
    assert reward_value(scaled, rec(v_long=30.0), 2.0) == pytest.approx(0.3 / 5.6)
    assert reward_value(scaled, rec(v_long=30.0, crashed=True), 2.0) == pytest.approx(-4.7 / 5.6)
    assert reward_value(raw, rec(v_long=30.0, crashed=True), 2.0) == pytest.approx(-4.7)


def test_A_values():
    assert reward_value(A, rec(v_long=30.0, dx=30.0), 2.0) == pytest.approx(1.0)
    assert reward_value(A, rec(v_long=20.0, dx=20.0), 2.0) == pytest.approx((1 / 3 + 1.0) / 2.5)


def test_env_kind_passes_env_reward_through():
    assert reward_value(DEFAULT, rec(env_reward=0.73), 2.0) == 0.73


def test_sanity_row():
    row = sanity_row(B, ENV_BASE)
    assert row["step_min_noncrash"] == pytest.approx(5.0 / 5.9)
    assert row["step_max_noncrash"] == pytest.approx(1.0)
    assert row["slow_safe_step"] == pytest.approx(5.6 / 5.9)
    assert row["slow_share_of_max"] == pytest.approx(5.6 / 5.9)
    assert row["collision_cost_seconds"] == pytest.approx(5 / 0.3)
    assert row["always_nonnegative"] is True
    d = sanity_row(DEFAULT, ENV_BASE)
    assert d["slow_safe_step"] == pytest.approx(1.0 / 1.5)
    assert d["step_max_noncrash"] == pytest.approx(1.0)
    assert d["collision_cost_seconds"] == pytest.approx(2.5)
