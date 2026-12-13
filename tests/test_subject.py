import json

import numpy as np
import pandas as pd
import pytest

from src.config import RunSpec
from src.eval.evaluate import episode_columns
from src.agents.baselines import make_baseline
from src.envs.make_env import EnvSpec
from src.eval.evaluate import evaluate
from src.eval.subject import baseline_subjects, curve_levels, eval_path, evaluate_subject, main
from src.train import train_run

RUN = RunSpec("ppo", "B", "medium", "none", "default", "kinematics", 0)


def test_baseline_subject(tiny_cfg, tmp_path):
    path = evaluate_subject("baseline__ttc_rule", "test", "final", tiny_cfg, tmp_path)
    assert path == eval_path(tmp_path, "test", "final", "baseline__ttc_rule")
    assert path == tmp_path / "test" / "eval" / "final" / "baseline__ttc_rule.csv"
    df = pd.read_csv(path)
    assert list(df.columns) == ["subject", "test_density", "shield_test"] + episode_columns(tiny_cfg)
    assert len(df) == 3 * 2 * 2
    assert set(df["test_density"]) == {"low", "medium", "high"} and set(df["shield_test"]) == {False, True}
    for _, group in df.groupby(["test_density", "shield_test"]):
        assert list(group["eval_seed"]) == [1_000_000, 1_000_001]
    assert (df.loc[~df["shield_test"], "interventions"] == 0).all()
    meta = json.loads(path.with_suffix(".json").read_text())
    assert (meta["subject"], meta["seed_set"], meta["n_episodes"]) == ("baseline__ttc_rule", "final", 2)
    assert len(meta["git_commit"]) == 40 and isinstance(meta["git_dirty"], bool)


def test_trained_run_is_scored_with_its_own_reward(tiny_cfg, tmp_path):
    train_run(RUN, "test", tiny_cfg, tmp_path)
    df = pd.read_csv(evaluate_subject(RUN.run_id, "test", "select", tiny_cfg, tmp_path))
    assert np.allclose(df["return_train"], df["return_B"])
    assert set(df["eval_seed"]) == {3_000_000, 3_000_001}


def test_finished_subject_is_skipped_and_unfinished_is_redone(tiny_cfg, tmp_path):
    path = evaluate_subject("baseline__idle", "test", "final", tiny_cfg, tmp_path)
    path.write_text("sentinel")
    evaluate_subject("baseline__idle", "test", "final", tiny_cfg, tmp_path)
    assert path.read_text() == "sentinel"
    path.with_suffix(".json").unlink()
    evaluate_subject("baseline__idle", "test", "final", tiny_cfg, tmp_path)
    assert "sentinel" not in path.read_text()


def test_unknown_or_unfinished_subject_is_an_error(tiny_cfg, tmp_path):
    with pytest.raises(ValueError):
        evaluate_subject("baseline__fastest", "test", "final", tiny_cfg, tmp_path)
    with pytest.raises(FileNotFoundError):
        evaluate_subject(RUN.run_id, "test", "final", tiny_cfg, tmp_path)


def test_cli(tmp_path):
    args = ["--scale", "test", "--subject", "baseline__slower", "--config-dir", "tests/fixtures/configs",
            "--results", str(tmp_path)]
    assert main(args) == 0
    assert eval_path(tmp_path, "test", "final", "baseline__slower").with_suffix(".json").exists()
    assert baseline_subjects() == ["baseline__random", "baseline__idle", "baseline__slower", "baseline__ttc_rule"]


def test_curve_levels_score_the_two_baselines_like_a_learning_curve_point(tiny_cfg):
    """Same seeds and episode count as the curves (`curve` set, curve_episodes), medium density, no shield."""
    levels = curve_levels(tiny_cfg, "test")
    assert set(levels) == {"ttc_rule", "idle"}
    seeds = [2_000_000, 2_000_001]
    assert tiny_cfg.eval_seeds("curve", tiny_cfg.scales["test"].curve_episodes) == seeds
    for name, level in levels.items():
        df = evaluate(make_baseline(name, tiny_cfg, seed=0), EnvSpec("medium", "default", False, "kinematics"),
                      tiny_cfg, seeds)
        assert level == pytest.approx(float(df["return_default"].mean()))
