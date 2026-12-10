import dataclasses
import json

import pandas as pd
import pytest

from scripts import evaluate_snapshots
from scripts.evaluate_snapshots import snapshot_jobs
from src.config import RunSpec
from src.eval.evaluate import episode_columns
from src.eval.snapshot_eval import evaluate_snapshot, main, snapshot_eval_path
from src.train import run_dir, snapshot_path, train_run

PPO = RunSpec("ppo", "default", "medium", "none", "default", "kinematics", 0)


def with_scale(cfg, **changes):
    return dataclasses.replace(cfg, scales={**cfg.scales, "test": dataclasses.replace(cfg.scales["test"], **changes)})


def test_snapshot_scores_like_the_final_model_of_a_run_that_stops_there(tiny_cfg, tmp_path):
    short_cfg = with_scale(tiny_cfg, total_steps=100, curve_points=2)
    long_cfg = with_scale(tiny_cfg, total_steps=200, curve_points=4, snapshot_steps=(100,))
    train_run(PPO, "test", short_cfg, tmp_path / "short")
    train_run(PPO, "test", long_cfg, tmp_path / "long")
    a = pd.read_csv(evaluate_snapshot(PPO.run_id, 100, "test", "calib", "medium", 3, short_cfg, tmp_path / "short"))
    b = pd.read_csv(evaluate_snapshot(PPO.run_id, 100, "test", "calib", "medium", 3, long_cfg, tmp_path / "long"))
    assert len(a) == 3 and set(a["step"]) == {100} and set(a["test_density"]) == {"medium"}
    assert not a["shield_test"].any() and list(a["eval_seed"]) == tiny_cfg.eval_seeds("calib", 3)
    assert set(episode_columns(tiny_cfg)) <= set(a.columns)
    pd.testing.assert_frame_equal(a.drop(columns="infer_ms"), b.drop(columns="infer_ms"))
    final = evaluate_snapshot(PPO.run_id, 200, "test", "calib", "medium", 3, long_cfg, tmp_path / "long")
    meta = json.loads(final.with_suffix(".json").read_text())
    assert meta["model"] == "model.pt" and meta["step"] == 200 and meta["n_episodes"] == 3
    assert json.loads(snapshot_eval_path(tmp_path / "long", "test", "calib", "medium", PPO.run_id, 100)
                      .with_suffix(".json").read_text())["model"] == "snapshots/step_100.pt"


def test_a_step_without_saved_weights_is_an_error(tiny_cfg, tmp_path):
    train_run(PPO, "test", tiny_cfg, tmp_path)
    with pytest.raises(FileNotFoundError, match="step_150"):
        evaluate_snapshot(PPO.run_id, 150, "test", "calib", "medium", 2, tiny_cfg, tmp_path)


def test_finished_evaluation_is_skipped(tiny_cfg, tmp_path):
    train_run(PPO, "test", tiny_cfg, tmp_path)
    path = evaluate_snapshot(PPO.run_id, 200, "test", "calib", "medium", 2, tiny_cfg, tmp_path)
    path.write_text("sentinel")
    assert evaluate_snapshot(PPO.run_id, 200, "test", "calib", "medium", 2, tiny_cfg, tmp_path).read_text() == \
        "sentinel"


def test_jobs_cover_every_snapshot_and_the_final_model(tiny_cfg):
    cfg = with_scale(tiny_cfg, snapshot_steps=(50, 120))
    jobs = snapshot_jobs(cfg, ["ONE"], "test")
    runs = {run_id for run_id, _ in jobs}
    assert runs and jobs == [(run_id, step) for run_id in sorted(runs) for step in (50, 120, 200)]


def test_cli(tiny_cfg, tmp_path):
    train_run(PPO, "test", tiny_cfg, tmp_path)
    args = ["--scale", "test", "--run-id", PPO.run_id, "--step", "200", "--seed-set", "calib", "--density", "high",
            "--episodes", "2", "--config-dir", "tests/fixtures/configs", "--results", str(tmp_path)]
    assert main(args) == 0
    df = pd.read_csv(snapshot_eval_path(tmp_path, "test", "calib", "high", PPO.run_id, 200))
    assert len(df) == 2 and set(df["test_density"]) == {"high"}


def test_densities_are_kept_apart(tiny_cfg, tmp_path):
    train_run(PPO, "test", tiny_cfg, tmp_path)
    medium = evaluate_snapshot(PPO.run_id, 200, "test", "calib", "medium", 2, tiny_cfg, tmp_path)
    high = evaluate_snapshot(PPO.run_id, 200, "test", "calib", "high", 2, tiny_cfg, tmp_path)
    assert medium != high and set(pd.read_csv(high)["test_density"]) == {"high"}


def test_evaluation_of_other_weights_or_another_episode_count_is_refused(tiny_cfg, tmp_path):
    cfg = with_scale(tiny_cfg, snapshot_steps=(100,))
    train_run(PPO, "test", cfg, tmp_path)
    evaluate_snapshot(PPO.run_id, 100, "test", "calib", "medium", 2, cfg, tmp_path)
    with pytest.raises(ValueError, match="stale"):
        evaluate_snapshot(PPO.run_id, 100, "test", "calib", "medium", 3, cfg, tmp_path)
    snap = snapshot_path(run_dir(tmp_path, "test", PPO.run_id), 100)
    snap.write_bytes(snap.read_bytes() + b"x")      # stands for weights retrained since the evaluation
    with pytest.raises(ValueError, match="stale"):
        evaluate_snapshot(PPO.run_id, 100, "test", "calib", "medium", 2, cfg, tmp_path)


def test_driver_evaluates_then_reports_stale_evaluations(tiny_cfg, tmp_path, capsys):
    run_id = "ddqn__default__medium__none__default__kinematics__s0"
    train_run(RunSpec.from_run_id(run_id), "test", tiny_cfg, tmp_path)
    args = ["--scale", "test", "--exp", "ONE", "--seed-set", "calib", "--jobs", "1", "--config-dir",
            "tests/fixtures/configs", "--results", str(tmp_path)]
    assert evaluate_snapshots.main(args + ["--episodes", "2"]) == 0
    assert snapshot_eval_path(tmp_path, "test", "calib", "medium", run_id, 200).exists()
    capsys.readouterr()
    assert evaluate_snapshots.main(args + ["--episodes", "3"]) == 1
    assert f"STALE {run_id} step 200" in capsys.readouterr().out
