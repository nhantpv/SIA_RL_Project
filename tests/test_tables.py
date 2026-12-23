import copy
import math

import numpy as np
import pandas as pd
import pytest

from src.eval.aggregate import load_curves, load_eval, load_run_meta, per_run
from src.eval.tables import (best_configs, pct_change, steps_to_level, steps_to_threshold, t0, t1, t2, t3, t4,
                             t5, t6, write_table)
from tests.synth import write_synthetic_results


def build(root, cfg, values, exps=("E1",)):
    write_synthetic_results(root, "smoke", cfg, exps=exps, values=values)
    return (per_run(load_eval(root, "smoke", "final"), cfg), per_run(load_eval(root, "smoke", "select"), cfg))


def speed_floor(k):
    if k["kind"] == "baseline":
        return {"mean_speed": 24.0}
    return {"mean_speed": 21.0 if k["reward"] == "B" else 27.0,
            "crashed": k["reward"] in ("default", "A") and not k["shield_test"]}


def test_pct_change_with_zero_baseline():
    assert pct_change(0.05, 0.10) == pytest.approx(-50.0)
    assert math.isnan(pct_change(0.05, 0.0)) and math.isnan(pct_change(0.0, 0.0))


def test_best_config_respects_the_speed_floor(tmp_path, cfg):
    _, select = build(tmp_path, cfg, speed_floor)
    best = best_configs(select, cfg).set_index(["algo", "shield_test"])["reward"]
    assert best[("ddqn", False)] == "C" and best[("ppo", False)] == "C"
    assert best[("ddqn", True)] == "default"


def test_best_config_falls_back_to_lowest_collision_rate(tmp_path, cfg):
    def values(k):
        if k["kind"] == "baseline":
            return {"mean_speed": 24.0}
        return {"mean_speed": 20.0, "crashed": k["reward"] in ("default", "A")}

    _, select = build(tmp_path, cfg, values)
    assert set(best_configs(select, cfg)["reward"]) == {"B"}


def test_t0_shape_and_zero_collision_baseline(tmp_path, cfg):
    final, select = build(tmp_path, cfg, speed_floor)
    table = t0(final, select, cfg)
    assert len(table) == (2 * 2 + 2) * 3
    assert set(table.loc[table["kind"] == "baseline", "algo"]) == {"ttc_rule", "slower"}
    assert not np.isinf(table.select_dtypes("number").to_numpy()).any()
    assert table["collision_pct_change"].isna().all() and table["collision_abs_change"].notna().all()
    rule = table[(table["algo"] == "ttc_rule") & (table["test_density"] == "medium")].iloc[0]
    assert rule["collision_rate_lo"] == pytest.approx(0.0, abs=1e-12) and rule["collision_rate_hi"] > 0.3
    assert table.loc[table["kind"] == "run", "speed_pct_change"].tolist() == pytest.approx([12.5] * 12)


def test_t1_and_t2(tmp_path, cfg):
    write_synthetic_results(tmp_path, "smoke", cfg, exps=["E1", "E3b"], seed_sets=("final",))
    runs = per_run(load_eval(tmp_path, "smoke"), cfg)
    one = t1(runs, cfg)
    assert len(one) == 8 + 4 and {"n_seeds", "collision_rate_iqm", "near_rate_1.5_hi", "min_ttc_std"} <= set(one.columns)
    two = t2(runs, cfg)
    assert len(two) == 8 + 2 and set(two["density"]) == {"medium", "mixed"}
    assert {"low_iqm", "medium_lo", "high_hi", "n_seeds"} <= set(two.columns)


def test_t1_no_crash_share_counts_episodes_without_a_crash(tmp_path, cfg):
    """Reward A crashes in every episode of seed 0, at step 40: the share is taken from `crashed`, not from steps."""
    write_synthetic_results(tmp_path, "smoke", cfg, exps=["E1"], seed_sets=("final",),
                            values=lambda k: {"crashed": k["reward"] == "A" and k["seed"] == 0, "steps": 40})
    one = t1(per_run(load_eval(tmp_path, "smoke"), cfg), cfg).set_index("label")
    assert one.loc["Double DQN A", "no_crash_rate_mean"] == 0.5
    assert one.loc["Double DQN B", "no_crash_rate_mean"] == 1.0
    for stat in ("iqm", "mean"):
        assert one[f"no_crash_rate_{stat}"].to_numpy() == pytest.approx(1 - one[f"collision_rate_{stat}"].to_numpy())


def test_steps_to_threshold():
    curves = pd.DataFrame({"subject": ["a"] * 3 + ["b"] * 3, "step": [100, 200, 300] * 2,
                           "return_train": [10.0, 18.0, 20.0, 10.0, 19.0, 20.0]})
    assert steps_to_threshold(curves) == 200
    assert math.isnan(steps_to_threshold(curves.assign(return_train=-1.0)))
    assert math.isnan(steps_to_threshold(curves.iloc[0:0]))


def test_steps_to_level_finds_the_first_step_and_counts_the_seeds_that_reach_it():
    curves = pd.DataFrame({"seed": [0] * 3 + [1] * 3, "step": [100, 200, 300] * 2,
                           "return_default": [10.0, 22.0, 30.0, 10.0, 18.0, 24.0]})
    assert steps_to_level(curves, 20.0) == (200.0, 2, 2)
    assert steps_to_level(curves, 25.0) == (300.0, 1, 2)
    step, reached, total = steps_to_level(curves, 31.0)
    assert math.isnan(step) and (reached, total) == (0, 2)


def test_t3_compares_the_curves_with_two_common_levels_and_counts_gradient_steps(tmp_path, cfg):
    write_synthetic_results(tmp_path, "smoke", cfg, exps=["E1", "TIMING"], seed_sets=("final",))
    runs, meta = per_run(load_eval(tmp_path, "smoke"), cfg), load_run_meta(tmp_path, "smoke")
    curves = load_curves(tmp_path, "smoke")
    value = float(curves["return_default"].iloc[0])          # synthetic curves are flat
    three = t3(meta, runs, curves, cfg, levels={"ttc_rule": value + 1, "idle": value - 1}).set_index("algo")
    for algo in ("ddqn", "ppo"):
        assert three.loc[algo, "level_ttc_rule"] == value + 1 and three.loc[algo, "level_idle"] == value - 1
        assert three.loc[algo, "steps_to_idle"] == "667" and three.loc[algo, "seeds_reaching_idle"] == "2/2"
        assert three.loc[algo, "steps_to_ttc_rule"] == "not reached in 2000 steps"
        assert three.loc[algo, "seeds_reaching_ttc_rule"] == "0/2"
    assert three.loc["ddqn", "grad_steps_per_env_step"] == 1.0
    assert three.loc["ppo", "grad_steps_per_env_step"] == pytest.approx(10 * 8 / 512)
    four_updates = copy.deepcopy(cfg)
    four_updates.algos["ddqn"]["default"]["updates_per_step"] = 4
    assert t3(meta, runs, curves, four_updates).set_index("algo").loc["ddqn", "grad_steps_per_env_step"] == 4.0


def test_t3_t5_t6(tmp_path, cfg):
    write_synthetic_results(tmp_path, "smoke", cfg, exps=["E1", "TIMING"], seed_sets=("final",))
    runs = per_run(load_eval(tmp_path, "smoke"), cfg)
    three = t3(load_run_meta(tmp_path, "smoke"), runs, load_curves(tmp_path, "smoke"), cfg)
    assert list(three["algo"]) == ["ddqn", "ppo"] and three["steps_per_second"].notna().all()
    five = t5(cfg).set_index("reward")
    assert five.loc["B", "slow_share_of_max"] == pytest.approx(5.6 / 5.9) and five.loc["B", "assessment"] == ""
    six = t6(cfg, load_run_meta(tmp_path, "smoke"))
    lr = six[(six["algo"] == "ddqn") & (six["parameter"] == "lr")]["value"].iloc[0]
    assert float(lr) == 5e-4 and "total_steps" in set(six["parameter"])


MAIN_RUN = "ddqn__A__medium__none__default__kinematics__s{}"


def test_t4_leaves_out_the_runs_of_other_experiments():
    """A sweep, mixed-density, shield-trained or occupancy run has the same algo and reward as a main run."""
    others = ["ddqn__A__medium__none__lr1e-3__kinematics__s0", "ddqn__A__mixed__none__default__kinematics__s0",
              "ddqn__A__medium__shield__default__kinematics__s0", "ddqn__A__medium__none__default__occupancy__s0"]
    subjects = [MAIN_RUN.format(0), "baseline__idle"] + others
    n = len(subjects)
    failures = pd.DataFrame({"subject": subjects, "algo": ["ddqn", "idle"] + ["ddqn"] * 4, "reward": ["A"] * n,
                             "test_density": ["high"] * n, "shield_test": [False] * n, "eval_seed": range(n),
                             "suggested": ["rear_end_by_ego"] * n, "category": [""] * n})
    assert t4(failures).set_index("algo")["count"].to_dict() == {"ddqn": 1, "idle": 1}


def test_t4_counts_confirmed_and_suggested_categories():
    failures = pd.DataFrame({
        "subject": [MAIN_RUN.format(0), MAIN_RUN.format(0), MAIN_RUN.format(1)], "kind": ["run"] * 3, "algo": ["ddqn"] * 3, "reward": ["A"] * 3,
        "test_density": ["high"] * 3, "shield_test": [False] * 3, "eval_seed": [1, 2, 3], "steps": [5, 9, 12],
        "crash_partner": ["front", "front", "rear"], "crash_lane_change": [False, True, False],
        "last_actions": ["IDLE>IDLE>FASTER"] * 3,
        "suggested": ["rear_end_by_ego", "lane_change_conflict", "hit_from_behind"],
        "category": ["rear_end_by_ego", "", ""]})
    table = t4(failures).set_index("category_used")
    assert table.loc["rear_end_by_ego", "count"] == 1 and table.loc["rear_end_by_ego", "confirmed"] == 1
    assert table.loc["lane_change_conflict", "confirmed"] == 0
    assert t4(failures.iloc[0:0]).empty


def test_write_table(tmp_path, cfg):
    write_table(t5(cfg), tmp_path, "T5")
    assert (tmp_path / "T5.csv").exists() and "slow_share_of_max" in (tmp_path / "T5.md").read_text()
