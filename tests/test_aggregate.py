import numpy as np
import pytest

from src.eval.aggregate import (commit_sets, load_curves, load_eval, load_run_meta, load_train_episodes,
                                main_runs, per_run, summarize_configs)
from tests.synth import write_synthetic_results


def values(k):
    return {"crashed": (not k["shield_test"]) and k["test_density"] == "high",
            "interventions": 4 if k["shield_test"] else 0}


@pytest.fixture(scope="module")
def tree(tmp_path_factory, cfg):
    root = tmp_path_factory.mktemp("results")
    write_synthetic_results(root, "smoke", cfg, exps=["E1", "E2"], values=values)
    return root


def test_load_eval_parses_subjects(tree):
    ev = load_eval(tree, "smoke")
    runs, base = ev[ev["kind"] == "run"], ev[ev["kind"] == "baseline"]
    assert set(runs["algo"]) == {"ddqn", "ppo"}
    assert set(runs["reward"]) == {"default", "A", "B", "C", "C_wc0.5", "C_wc1", "C_wc5", "C_wc10"}
    assert set(base["algo"]) == {"random", "idle", "slower", "ttc_rule"} and (base["density"] == "none").all()
    assert load_eval(tree, "smoke", "curve").empty


def test_per_run_metrics(tree, cfg):
    runs = per_run(load_eval(tree, "smoke"), cfg)
    assert len(runs) == (16 + 8 + 4) * 3 * 2
    assert (runs["episodes"] == 4).all()
    high = runs[(runs["test_density"] == "high") & ~runs["shield_test"]]
    assert (high["collision_rate"] == 1).all() and (high["crashes"] == 4).all()
    assert (runs.loc[runs["shield_test"], "collision_rate"] == 0).all()
    assert (runs.loc[runs["shield_test"], "intervention_rate"] == 10.0).all()
    assert (runs.loc[~runs["shield_test"], "intervention_rate"] == 0).all()
    assert {"near_rate_1.5", "near_rate_2", "near_rate_3", "rps_B", "return_train"} <= set(runs.columns)
    shares = runs[[c for c in runs.columns if c.startswith("act_share_")]].sum(axis=1)
    assert np.allclose(shares, 1.0)
    assert len(main_runs(runs)) == (16 + 8) * 3 * 2


def test_rates_are_pooled_over_steps(tree, cfg):
    ev = load_eval(tree, "smoke")
    two = ev[(ev["subject"] == "baseline__idle") & (ev["test_density"] == "low") & ~ev["shield_test"]].head(2).copy()
    two["steps"], two["near_2"], two["interventions"], two["return_B"] = [10, 30], [2, 2], [4, 0], [5.0, 15.0]
    row = per_run(two, cfg).iloc[0]
    assert row["near_rate_2"] == pytest.approx(10.0) and row["intervention_rate"] == pytest.approx(10.0)
    assert row["rps_B"] == pytest.approx(0.5) and row["return_B"] == pytest.approx(10.0)


def test_summarize_configs(tree, cfg):
    runs = per_run(load_eval(tree, "smoke"), cfg)
    medium = runs[(runs["kind"] == "run") & (runs["test_density"] == "medium") & ~runs["shield_test"]]
    s = summarize_configs(medium, "collision_rate", by=["algo", "reward"])
    assert list(s.columns) == ["algo", "reward", "n", "mean", "std", "iqm", "ci_low", "ci_high"]
    s = s.set_index(["algo", "reward"])
    assert s.loc[("ddqn", "A"), "n"] == 2 and s.loc[("ddqn", "C_wc10"), "n"] == 1


def test_run_meta_curves_and_commits(tree):
    meta = load_run_meta(tree, "smoke")
    assert len(meta) == 24
    assert {"total_steps", "steps_per_second", "git_commit", "git_dirty", "algo", "seed"} <= set(meta.columns)
    curves = load_curves(tree, "smoke")
    assert len(curves) == 24 * 3 and {"step", "crashed", "return_train", "algo", "seed"} <= set(curves.columns)
    assert len(load_train_episodes(tree, "smoke")) == 24 * 10
    assert commit_sets(tree, "smoke") == {"train": ["a" * 40], "eval": ["a" * 40]}


def test_unfinished_runs_and_evaluations_are_ignored(tmp_path, cfg):
    write_synthetic_results(tmp_path, "smoke", cfg, exps=["E1_P0"], seed_sets=("final",))
    (next((tmp_path / "smoke" / "runs").iterdir()) / "DONE").unlink()
    (tmp_path / "smoke" / "eval" / "final" / "baseline__idle.json").unlink()
    assert len(load_run_meta(tmp_path, "smoke")) == 8 - 1
    assert "baseline__idle" not in set(load_eval(tmp_path, "smoke")["subject"])
