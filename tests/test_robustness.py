import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.envs.record import StepRecord
from src.envs.rewards import reward_value
from src.eval.robustness import crossed_ci, crossed_diff, matrix, return_under
from src.eval.stats import bootstrap_ci


def sample(rng, seeds=5, episodes=50, seed_sd=0.06, episode_sd=0.35, noise=0.2):
    return (rng.normal(0, seed_sd, (seeds, 1)) + rng.normal(0, episode_sd, (1, episodes))
            + rng.normal(0, noise, (seeds, episodes)))


def test_crossed_interval_covers_where_the_seed_bootstrap_does_not():
    """Episodes shared by all runs move every run together: resampling seeds alone cannot see it."""
    rng = np.random.default_rng(0)
    crossed = boot = 0
    for _ in range(400):
        x = sample(rng)
        _, lo, hi = crossed_ci(x)
        crossed += lo <= 0 <= hi
        lo, hi = bootstrap_ci(x.mean(axis=1), n_boot=1000)
        boot += lo <= 0 <= hi
    assert crossed / 400 >= 0.93
    assert boot / 400 < 0.80


def test_one_row_uses_the_episodes_only():
    x = np.array([[0.0, 1.0, 0.0, 1.0]])
    mean, lo, hi = crossed_ci(x)
    assert mean == 0.5 and hi - mean == pytest.approx(mean - lo)


def test_pairing_removes_the_shared_part():
    rng = np.random.default_rng(1)
    x = sample(rng, seed_sd=0.5)
    d, lo, hi = crossed_diff(x + 0.1, x, paired=True)
    assert d == pytest.approx(0.1) and hi - lo < 1e-9
    _, lo2, hi2 = crossed_diff(x + 0.1, x, paired=False)
    assert hi2 - lo2 > 0.1


def test_sides_need_the_same_episodes():
    with pytest.raises(ValueError, match="same episodes"):
        crossed_diff(np.zeros((5, 50)), np.zeros((5, 40)), paired=False)
    evals = pd.DataFrame({"seed": [0, 0, 1], "eval_seed": [7, 8, 7], "crashed": [True, False, True]})
    with pytest.raises(ValueError, match="same episodes"):
        matrix(evals)


def record(crashed, v_long, ttc):
    return StepRecord(t=1, x=0.0, dx=v_long, speed=v_long, v_long=v_long, lane=1, target_lane=1, target_speed=25.0,
                      crashed=crashed, front_gap=30.0, front_ttc=ttc, proposed_action=1, executed_action=1,
                      shield_reason="", lane_changed=True, speed_changed=False, env_reward=0.0, crash_partner="")


def test_return_under_another_collision_weight_matches_the_reward_itself():
    cfg = load_config("configs")
    records = [record(False, 25.0, 9.0), record(False, 28.0, 1.0), record(True, 22.0, 0.5)]
    score = lambda name: sum(reward_value(cfg.rewards[name], r, cfg.ttc_threshold) for r in records)  # noqa: E731
    row = pd.DataFrame({"return_C": [score("C")], "steps": [3], "crashed": [True]})
    for name, weight in (("C_wc0.5", 0.5), ("C", 2.0), ("C_wc10", 10.0)):
        assert return_under(row, weight, cfg).iloc[0] == pytest.approx(score(name))
