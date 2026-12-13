import dataclasses

import pytest

from src.eval.aggregate import load_eval, per_run
from src.eval.hypotheses import h1a, h1b, h1b_pairs, h2, h3b, q4, shield_training, verdicts
from tests.synth import write_synthetic_results


def build(root, cfg, values, exps=("E1", "E2")):
    write_synthetic_results(root, "smoke", cfg, exps=exps, seed_sets=("final",), values=values)
    return per_run(load_eval(root, "smoke"), cfg)


def verdict(runs, cfg, name):
    return verdicts(runs, cfg).set_index("hypothesis").loc[name, "verdict"]


def test_h1a_supported_when_collisions_and_speed_fall_with_the_weight(tmp_path, cfg):
    def values(k):
        w = abs(cfg.rewards[k["reward"]].weights.get("collision", -1.0))
        return {"crashed": w < 2, "mean_speed": 30.0 - w}

    runs = build(tmp_path, cfg, values)
    table = h1a(runs, cfg)
    assert set(table["algo"]) == {"ddqn", "ppo"} and (table["n_runs"] == 5).all()
    assert (table["rho_collision_hi"] < 0).all() and (table["rho_speed_hi"] < 0).all()
    assert verdict(runs, cfg, "H1a") == "supported"


def test_h1a_rejected_when_speed_does_not_change(tmp_path, cfg):
    runs = build(tmp_path, cfg, lambda k: {"crashed": k["reward"] in ("C_wc0.5", "C_wc1")})
    assert verdict(runs, cfg, "H1a") == "rejected"


def test_h1b_compares_rankings_under_each_scoring_reward(tmp_path, cfg):
    def values(k):
        unsafe = k["reward"] == "A"
        out = {"crashed": unsafe, "return_default": 35.0 if unsafe else 30.0}
        out.update({f"return_{r}": 10.0 if unsafe else 30.0 for r in ("A", "B", "C")})
        return out

    runs = build(tmp_path, cfg, values, exps=("E1",))
    assert len(h1b(runs, cfg)) == 4 * 8
    pairs = h1b_pairs(runs, cfg)
    assert len(pairs) == 4 * 28
    # under Default, ddqn/A and ppo/A each beat the 6 safe configurations on return while colliding more
    assert pairs.groupby("scoring_reward")["conflict"].sum().to_dict() == {"default": 12, "A": 0, "B": 0, "C": 0}
    assert set(pairs[pairs["conflict"]]["higher"]) == {"ddqn/A", "ppo/A"}
    assert verdict(runs, cfg, "H1b") == "supported"


def test_h1b_rejected_when_rankings_differ_only_by_ties(tmp_path, cfg):
    order = [(a, r) for a in ("ddqn", "ppo") for r in ("default", "A", "B", "C")]

    def values(k):
        i = order.index((k["algo"], k["reward"])) if (k["algo"], k["reward"]) in order else 0
        return {"crashed": i >= 6, **{f"return_{r}": 40.0 - i for r in ("default", "A", "B", "C")}}

    runs = build(tmp_path, cfg, values, exps=("E1",))
    assert not h1b_pairs(runs, cfg)["conflict"].any()
    assert verdict(runs, cfg, "H1b") == "rejected"


def test_h1b_ignores_a_pair_whose_collision_difference_is_within_noise(tmp_path, cfg):
    """Reward A gives more return in every run but collides in only one of its two seeds: no conflict yet."""
    def values(k):
        unsafe = k["reward"] == "A"
        return {"crashed": unsafe and k["seed"] == 0, "return_default": 35.0 if unsafe else 30.0}

    runs = build(tmp_path, cfg, values, exps=("E1",))
    pairs = h1b_pairs(runs, cfg)
    a_vs_safe = pairs[(pairs["scoring_reward"] == "default") & (pairs["higher"] == "ddqn/A")
                      & (pairs["lower"] == "ddqn/B")].iloc[0]
    assert a_vs_safe["return_lo"] > 0 and a_vs_safe["collision_diff"] == 0.5 and a_vs_safe["collision_lo"] <= 0
    assert not pairs["conflict"].any()
    assert verdict(runs, cfg, "H1b") == "rejected"


def test_h2_under_both_decision_rules(tmp_path, cfg):
    worse = build(tmp_path / "a", cfg, lambda k: {"crashed": k["kind"] == "run" and k["test_density"] == "high"},
                  exps=("E1",))
    same = build(tmp_path / "b", cfg, lambda k: {}, exps=("E1",))
    table = h2(worse, cfg)
    assert len(table) == 8 and (table["diff"] == 1.0).all() and (table["diff_lo"] > 0).all()
    strict = dataclasses.replace(cfg, decision_rule="ci_overlap")
    for config in (cfg, strict):
        assert verdict(worse, config, "H2") == "supported"
        assert verdict(same, config, "H2") == "rejected"


def test_h2_is_read_against_the_rise_of_the_always_slower_floor(tmp_path, cfg):
    """Every policy and the always-SLOWER baseline collide more at high density by the same amount: not supported."""
    runs = build(tmp_path, cfg, lambda k: {"crashed": k["test_density"] == "high"}, exps=("E1",))
    table = h2(runs, cfg)
    assert (table["floor_medium"] == 0.0).all() and (table["floor_high"] == 1.0).all()
    assert (table["floor_diff"] == 1.0).all() and (table["diff"] == 1.0).all()
    assert table["pass_vs_zero"].all() and not table["pass_vs_floor"].any()
    for config in (cfg, dataclasses.replace(cfg, decision_rule="ci_overlap")):
        assert verdict(runs, config, "H2") == "rejected"


def test_h2_without_the_slower_baseline_has_no_data(tmp_path, cfg):
    runs = build(tmp_path, cfg, lambda k: {"crashed": k["test_density"] == "high"}, exps=("E1",))
    assert verdict(runs[runs["kind"] == "run"], cfg, "H2") == "no data"


def test_h3a_and_h3b(tmp_path, cfg):
    def values(k):
        return {"crashed": (not k["shield_test"]) and k["test_density"] != "low",
                "interventions": {"low": 2, "medium": 4, "high": 8}[k["test_density"]] if k["shield_test"] else 0}

    runs = build(tmp_path, cfg, values, exps=("E1",))
    assert verdict(runs, cfg, "H3a") == "supported" and verdict(runs, cfg, "H3b") == "supported"
    assert h3b(runs, cfg)["diff"].tolist() == pytest.approx([15.0] * 8)


def test_h3a_rejected_when_reward_b_alone_is_as_safe(tmp_path, cfg):
    def values(k):
        return {"crashed": (not k["shield_test"]) and k["reward"] != "B" and k["test_density"] != "low"}

    assert verdict(build(tmp_path, cfg, values, exps=("E1",)), cfg, "H3a") == "rejected"


def test_missing_experiments_give_no_data(tmp_path, cfg):
    table = verdicts(build(tmp_path, cfg, None, exps=("E1_P0",)), cfg)
    assert list(table["hypothesis"]) == ["H1a", "H1b", "H2", "H3a", "H3b"]
    assert list(table.columns) == ["hypothesis", "verdict", "rule", "detail"]
    assert table.set_index("hypothesis").loc["H1a", "verdict"] == "no data"


def test_q4_compares_the_two_algorithms_per_reward(tmp_path, cfg):
    def values(k):
        return {"crashed": k["algo"] == "ddqn",
                "mean_speed": (20.0 if k["algo"] == "ddqn" else 25.0) + k["seed"]}

    runs = build(tmp_path, cfg, values, exps=("E1",))
    table = q4(runs, cfg).set_index(["reward", "metric"])
    assert len(table) == 4 * 2
    crash, speed = table.loc[("B", "collision_rate")], table.loc[("B", "mean_speed")]
    assert (crash["n_ddqn"], crash["n_ppo"], crash["ddqn_iqm"], crash["ppo_iqm"]) == (2, 2, 1.0, 0.0)
    assert crash["p_ddqn_gt_ppo"] == 1.0 and 0 < crash["mann_whitney_p"] <= 1
    assert speed["p_ddqn_gt_ppo"] == 0.0 and speed["mann_whitney_p"] == pytest.approx(1 / 3)


def test_shield_training_table(tmp_path, cfg):
    def values(k):
        if not k["shield_test"]:
            return {}
        return {"interventions": 2 if k["shield_train"] != "none" else 8}

    table = shield_training(build(tmp_path, cfg, values, exps=("E1", "E4b")), cfg)
    assert len(table) == 2 * 2 * 2 * 3 and (table["n"] == 2).all()
    table = table.set_index(["algo", "shield_train", "shield_test", "test_density"])
    assert table.loc[("ppo", "shield", True, "high"), "intervention_rate_iqm"] == pytest.approx(5.0)
    assert table.loc[("ppo", "none", True, "high"), "intervention_rate_iqm"] == pytest.approx(20.0)
