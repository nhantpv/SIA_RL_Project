import math

import numpy as np
import pandas as pd
import pytest

from src.agents.baselines import make_baseline
from src.envs.make_env import EnvSpec
from src.envs.record import ACTION_NAMES, IDLE, LANE_LEFT, LANE_RIGHT, SHIELD_REASONS
from src.envs.rewards import reward_value
from src.eval.evaluate import GAP_CAP, TTC_CAP, episode_columns, episode_row, evaluate
from tests.helpers import rec


def test_episode_row_from_hand_built_records(cfg):
    records = [
        rec(t=1, dx=25.0, speed=25.0, v_long=25.0, proposed_action=3, executed_action=3, speed_changed=True),
        rec(t=2, dx=28.0, speed=28.0, v_long=28.0, front_ttc=2.5, front_gap=40.0, proposed_action=0,
            executed_action=0, lane_changed=True),
        rec(t=3, dx=30.0, speed=30.0, v_long=30.0, front_ttc=1.8, front_gap=20.0, proposed_action=2,
            executed_action=2, lane_changed=True),
        rec(t=4, dx=30.0, speed=30.0, v_long=30.0, front_ttc=1.2, front_gap=10.0, proposed_action=3,
            executed_action=1, shield_reason="faster_blocked"),
        rec(t=5, dx=29.0, speed=29.0, v_long=29.0, front_ttc=0.4, front_gap=2.0, proposed_action=1,
            executed_action=4, shield_reason="emergency_brake", crashed=True, crash_partner="front", env_reward=0.0),
    ]
    row = episode_row(records, env_return=3.2, infer_ms=0.5, eval_seed=1_000_007, cfg=cfg)
    assert row["eval_seed"] == 1_000_007 and row["steps"] == 5 and row["crashed"] is True
    assert row["mean_speed"] == pytest.approx(28.4)
    assert row["progress"] == pytest.approx(142.0)
    assert row["mean_front_gap"] == pytest.approx((200 + 40 + 20 + 10 + 2) / 5)
    assert row["min_ttc"] == pytest.approx(0.4)
    assert (row["near_1.5"], row["near_2"], row["near_3"]) == (2, 3, 4)
    assert row["lane_changes"] == 2 and row["lane_reversals"] == 1
    assert [row[f"act_{n}"] for n in ACTION_NAMES] == [1, 1, 1, 2, 0]
    assert row["interventions"] == 2
    assert [row[f"int_{r}"] for r in SHIELD_REASONS] == [0, 1, 1]
    assert row["return_train"] == 3.2
    assert row["return_default"] == pytest.approx(3.2) and row["rps_default"] == pytest.approx(0.64)
    assert row["return_B"] == pytest.approx(sum(reward_value(cfg.rewards["B"], r, 2.0) for r in records))
    assert row["crash_partner"] == "front" and row["crash_lane_change"] is False
    assert row["last_actions"] == "LANE_RIGHT>IDLE>SLOWER"


@pytest.mark.parametrize("moves,expected", [
    ({1: LANE_LEFT, 4: LANE_RIGHT}, 1),
    ({1: LANE_LEFT, 5: LANE_RIGHT}, 0),
    ({1: LANE_LEFT, 2: LANE_LEFT}, 0),
    ({1: LANE_LEFT, 2: LANE_RIGHT, 3: LANE_LEFT}, 2),
])
def test_lane_reversal_rule(cfg, moves, expected):
    records = [rec(t=t, executed_action=moves.get(t, IDLE), proposed_action=moves.get(t, IDLE),
                   lane_changed=t in moves) for t in range(1, 7)]
    assert episode_row(records, 0.0, 0.0, 0, cfg)["lane_reversals"] == expected


def test_no_front_vehicle_episode_has_finite_metrics(tiny_cfg):
    df = evaluate(make_baseline("slower", tiny_cfg), EnvSpec("medium", "default", False), tiny_cfg,
                  seeds=[1_000_000, 1_000_001], overrides={"vehicles_count": 0})
    assert np.isfinite(df.select_dtypes("number").to_numpy()).all()
    assert (df["min_ttc"] == TTC_CAP).all() and (df["mean_front_gap"] == GAP_CAP).all()
    assert (df["near_2"] == 0).all() and not df["crashed"].any()
    assert (df["steps"] == 6).all()


def test_evaluate_is_paired_and_reproducible(tiny_cfg):
    seeds = tiny_cfg.eval_seeds("final", 3)
    spec = EnvSpec("medium", "C", False)
    df = evaluate(make_baseline("idle", tiny_cfg), spec, tiny_cfg, seeds)
    assert list(df.columns) == episode_columns(tiny_cfg)
    assert list(df["eval_seed"]) == seeds
    again = evaluate(make_baseline("idle", tiny_cfg), spec, tiny_cfg, seeds)
    pd.testing.assert_frame_equal(df.drop(columns="infer_ms"), again.drop(columns="infer_ms"))


def test_action_counts_use_the_proposed_action(tiny_cfg):
    df = evaluate(make_baseline("random", tiny_cfg, seed=1), EnvSpec("high", "default", True), tiny_cfg,
                  tiny_cfg.eval_seeds("final", 3))
    assert (df[[f"act_{n}" for n in ACTION_NAMES]].sum(axis=1) == df["steps"]).all()
    assert (df[[f"int_{r}" for r in SHIELD_REASONS]].sum(axis=1) == df["interventions"]).all()
    assert (df["interventions"] <= df["steps"]).all()


def test_random_baseline_episode_does_not_depend_on_earlier_episodes(tiny_cfg):
    spec, seeds = EnvSpec("high", "default", False), tiny_cfg.eval_seeds("final", 3)
    full = evaluate(make_baseline("random", tiny_cfg), spec, tiny_cfg, seeds)
    last = evaluate(make_baseline("random", tiny_cfg), spec, tiny_cfg, seeds[2:])
    pd.testing.assert_frame_equal(full.iloc[2:].reset_index(drop=True).drop(columns="infer_ms"),
                                  last.drop(columns="infer_ms"))
