import dataclasses
import json
import random
import subprocess

import numpy as np
import pandas as pd
import pytest
import torch

import src.train as train_mod
from src.config import RunSpec
from src.provenance import git_state, library_versions
from src.train import config_matches, is_done, main, run_dir, train_run

RUN = RunSpec("ddqn", "default", "medium", "none", "default", "kinematics", 0)
FILES = {"config.json", "train_episodes.csv", "curve.csv", "model.pt", "timing.json", "DONE"}


def test_run_directory_contents(tiny_cfg, tmp_path):
    d = train_run(RUN, "test", tiny_cfg, tmp_path)
    assert d == run_dir(tmp_path, "test", RUN.run_id) == tmp_path / "test" / "runs" / RUN.run_id
    assert {p.name for p in d.iterdir()} == FILES
    c = json.loads((d / "config.json").read_text())
    assert c["run_id"] == RUN.run_id and c["run"]["algo"] == "ddqn" and c["total_steps"] == 200
    assert c["algo_params"]["lr"] == 5e-4 and c["env_config"]["vehicles_count"] == 6
    assert c["ttc_threshold"] == 2.0 and c["shield"]["variant"] == "S0"
    assert c["train_densities"] == {"medium": {"vehicles_density": 1.0, "vehicles_count": 6}}
    assert set(c["versions"]) == {"python", "highway_env", "gymnasium", "torch", "numpy"}
    assert isinstance(c["git_dirty"], bool) and c["git_commit"]
    curve = pd.read_csv(d / "curve.csv")
    assert list(curve["step"]) == [100, 200]
    assert {"crashed", "mean_speed", "return_train", "diag_loss", "diag_epsilon"} <= set(curve.columns)
    eps = pd.read_csv(d / "train_episodes.csv")
    assert list(eps.columns) == ["episode", "step", "ret", "length", "crashed", "mean_speed",
                                 "interventions", "density"]
    assert eps["step"].is_monotonic_increasing and eps["step"].iloc[-1] <= 200
    timing = json.loads((d / "timing.json").read_text())
    assert set(timing) == {"train_seconds", "eval_seconds", "steps_per_second", "resumes"}
    assert timing["steps_per_second"] > 0 and timing["resumes"] == 0


def test_finished_run_is_skipped(tiny_cfg, tmp_path):
    d = train_run(RUN, "test", tiny_cfg, tmp_path)
    (d / "model.pt").write_bytes(b"sentinel")
    train_run(RUN, "test", tiny_cfg, tmp_path)
    assert (d / "model.pt").read_bytes() == b"sentinel"


def test_partial_run_is_restarted(tiny_cfg, tmp_path):
    d = run_dir(tmp_path, "test", RUN.run_id)
    d.mkdir(parents=True)
    (d / "train_episodes.csv").write_text("garbage from an interrupted run")
    (d / "leftover.tmp").write_text("x")
    assert not is_done(d)
    train_run(RUN, "test", tiny_cfg, tmp_path)
    assert is_done(d) and not (d / "leftover.tmp").exists()
    assert "garbage" not in (d / "train_episodes.csv").read_text()


def test_training_is_reproducible(tiny_cfg, tmp_path):
    a = train_run(RUN, "test", tiny_cfg, tmp_path / "a")
    b = train_run(RUN, "test", tiny_cfg, tmp_path / "b")
    assert (a / "train_episodes.csv").read_text() == (b / "train_episodes.csv").read_text()
    ca, cb = (pd.read_csv(p / "curve.csv").drop(columns="infer_ms") for p in (a, b))
    pd.testing.assert_frame_equal(ca, cb)


def test_scale_without_step_budget_is_refused(tiny_cfg, tmp_path):
    with pytest.raises(ValueError, match="K3"):
        train_run(RUN, "nosteps", tiny_cfg, tmp_path)
    assert not run_dir(tmp_path, "nosteps", RUN.run_id).exists()


def test_finished_run_with_a_changed_config_is_stale(tiny_cfg, tmp_path):
    plain = RUN
    with_ttc = RunSpec("ddqn", "C", "medium", "none", "default", "kinematics", 0)
    shielded = RunSpec("ddqn", "default", "medium", "shield", "default", "kinematics", 0)
    dirs = {r: train_run(r, "test", tiny_cfg, tmp_path) for r in (plain, with_ttc, shielded)}

    def matches(cfg):
        return [config_matches(dirs[r], r, "test", cfg) for r in (plain, with_ttc, shielded)]

    assert matches(tiny_cfg) == [True, True, True]
    other_shield = dataclasses.replace(tiny_cfg.shield, variant="S1")
    assert matches(dataclasses.replace(tiny_cfg, shield=other_shield)) == [True, True, False]
    assert matches(dataclasses.replace(tiny_cfg, ttc_threshold=3.0)) == [True, False, False]
    assert matches(dataclasses.replace(tiny_cfg, intervention_penalty=0.5)) == [True, True, True]
    rewards = dict(tiny_cfg.rewards)
    rewards["C"] = dataclasses.replace(rewards["C"], normalize="scale")
    changed = dataclasses.replace(tiny_cfg, rewards=rewards)
    assert matches(changed) == [True, False, True]
    with pytest.raises(ValueError, match="superseded"):
        train_run(with_ttc, "test", changed, tmp_path)
    assert is_done(dirs[with_ttc])


def test_ppo_with_shield_penalty_and_mixed_density(tiny_cfg, tmp_path):
    run = RunSpec("ppo", "C", "mixed", "shield_pen", "default", "kinematics", 1)
    d = train_run(run, "test", tiny_cfg, tmp_path)
    assert is_done(d)
    assert set(pd.read_csv(d / "train_episodes.csv")["density"]) <= {"low", "medium", "high"}
    assert "diag_approx_kl" in pd.read_csv(d / "curve.csv").columns


class Crash(Exception):
    pass


def crash_after(monkeypatch, step):
    """Make training stop with Crash once `step` is complete, as a machine that goes down would."""
    real = train_mod.training_loop

    def loop(*args, on_step_end=None, **kwargs):
        def end(state):
            on_step_end(state)
            if state.step == step:
                raise Crash
        return real(*args, on_step_end=end, **kwargs)

    monkeypatch.setattr(train_mod, "training_loop", loop)


CLEAN = {"commit": "a" * 40, "dirty": False}


@pytest.fixture
def clean_git(monkeypatch):
    monkeypatch.setattr(train_mod, "git_state", lambda: dict(CLEAN))


def interrupt(run, cfg, root, step=150):
    with pytest.MonkeyPatch.context() as m:
        crash_after(m, step)
        with pytest.raises(Crash):
            train_run(run, "test", cfg, root)
    return run_dir(root, "test", run.run_id)


def assert_same_results(a, b):
    assert (a / "train_episodes.csv").read_text() == (b / "train_episodes.csv").read_text()
    ca, cb = (pd.read_csv(p / "curve.csv").drop(columns="infer_ms") for p in (a, b))
    pd.testing.assert_frame_equal(ca, cb)
    ma, mb = (torch.load(p / "model.pt", weights_only=True) for p in (a, b))
    assert ma.keys() == mb.keys()
    for net in ma:
        assert ma[net].keys() == mb[net].keys()
        for k in ma[net]:
            assert torch.equal(ma[net][k], mb[net][k]), (net, k)


RESUMED = [RUN, RunSpec("ppo", "default", "medium", "none", "default", "kinematics", 0),
           RunSpec("ppo", "default", "mixed", "shield", "default", "kinematics", 0)]


@pytest.mark.parametrize("run", RESUMED, ids=lambda r: r.run_id)
def test_interrupted_run_resumes_and_matches_an_uninterrupted_one(tiny_cfg, tmp_path, clean_git, capsys, run):
    ref = train_run(run, "test", tiny_cfg, tmp_path / "ref")
    d = interrupt(run, tiny_cfg, tmp_path / "cut")
    assert (d / "checkpoint.pt").exists() and not is_done(d)
    random.seed(123)            # a fresh process starts with other global random states
    np.random.seed(123)
    torch.manual_seed(123)
    capsys.readouterr()
    train_run(run, "test", tiny_cfg, tmp_path / "cut")
    assert f"resuming {run.run_id} from step 100" in capsys.readouterr().out
    assert_same_results(ref, d)
    assert json.loads((d / "timing.json").read_text())["resumes"] == 1
    assert {p.name for p in d.iterdir()} == FILES


WITH_TTC = RunSpec("ddqn", "C", "medium", "none", "default", "kinematics", 0)


@pytest.mark.parametrize("change", ["commit", "dirty_now", "dirty_then", "unknown", "config", "versions"])
def test_checkpoint_is_not_resumed_when_something_changed(tiny_cfg, tmp_path, monkeypatch, capsys, change):
    then = dict(CLEAN, dirty=True) if change == "dirty_then" else dict(CLEAN)
    if change == "unknown":     # git could not be read, at the start and now: the code may have changed
        then["commit"] = "unknown"
    monkeypatch.setattr(train_mod, "git_state", lambda: dict(then))
    d = interrupt(WITH_TTC, tiny_cfg, tmp_path)
    assert (d / "checkpoint.pt").exists()
    started = capsys.readouterr().out
    assert (f"warning: {WITH_TTC.run_id}" in started) == (change in ("dirty_then", "unknown"))
    now, cfg = dict(then) if change == "unknown" else dict(CLEAN), tiny_cfg
    if change == "commit":
        now["commit"] = "b" * 40
    if change == "dirty_now":
        now["dirty"] = True
    if change == "config":
        cfg = dataclasses.replace(tiny_cfg, ttc_threshold=3.0)
    if change == "versions":
        monkeypatch.setattr(train_mod, "library_versions", lambda: {**library_versions(), "torch": "0.0"})
    monkeypatch.setattr(train_mod, "git_state", lambda: dict(now))
    train_run(WITH_TTC, "test", cfg, tmp_path)
    assert f"not resuming {WITH_TTC.run_id}: " in capsys.readouterr().out
    assert is_done(d) and json.loads((d / "timing.json").read_text())["resumes"] == 0
    assert json.loads((d / "config.json").read_text())["ttc_threshold"] == cfg.ttc_threshold


@pytest.mark.parametrize("failing", ["save", "cleanup"])
def test_a_failed_checkpoint_file_operation_does_not_stop_the_run(tiny_cfg, tmp_path, clean_git, monkeypatch,
                                                                  capsys, failing):
    """Antivirus or the indexer holding a fresh file, or a full disk: the run goes on without that checkpoint."""
    def refuse(*args, **kwargs):
        raise PermissionError(13, "The process cannot access the file because it is being used")

    if failing == "save":
        monkeypatch.setattr(train_mod.os, "replace", refuse)
    else:
        monkeypatch.setattr(train_mod.Path, "unlink", refuse)
    d = train_run(RUN, "test", tiny_cfg, tmp_path)
    assert is_done(d) and (d / "model.pt").exists() and (d / "timing.json").exists()
    assert "warning: " in capsys.readouterr().out


def test_leftover_temp_file_and_unreadable_checkpoint(tiny_cfg, tmp_path, clean_git):
    d = interrupt(RUN, tiny_cfg, tmp_path / "tmp_left")
    (d / "checkpoint.pt.tmp").write_bytes(b"half-written")
    train_run(RUN, "test", tiny_cfg, tmp_path / "tmp_left")
    assert json.loads((d / "timing.json").read_text())["resumes"] == 1
    assert {p.name for p in d.iterdir()} == FILES

    d = interrupt(RUN, tiny_cfg, tmp_path / "broken")
    (d / "checkpoint.pt").write_bytes(b"not a checkpoint")
    train_run(RUN, "test", tiny_cfg, tmp_path / "broken")
    assert is_done(d) and json.loads((d / "timing.json").read_text())["resumes"] == 0


def test_cli(tmp_path):
    args = ["--scale", "test", "--run-id", RUN.run_id, "--config-dir", "tests/fixtures/configs",
            "--results", str(tmp_path)]
    assert main(args) == 0
    assert is_done(run_dir(tmp_path, "test", RUN.run_id))


def test_git_state_and_versions():
    state = git_state()
    assert set(state) == {"commit", "dirty"} and isinstance(state["dirty"], bool)
    assert len(state["commit"]) == 40
    assert set(library_versions()) == {"python", "highway_env", "gymnasium", "torch", "numpy"}


def test_git_state_tracks_code_and_config_only(tmp_path):
    def git(*args):
        done = subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True)
        return done.stdout.strip()

    git("init")
    git("config", "user.name", "test")
    git("config", "user.email", "test@example.com")
    git("config", "commit.gpgsign", "false")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    git("add", ".")
    git("commit", "-m", "code")
    code_commit = git("rev-parse", "HEAD")
    assert git_state(tmp_path) == {"commit": code_commit, "dirty": False}
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "r.csv").write_text("1\n")
    assert git_state(tmp_path) == {"commit": code_commit, "dirty": False}
    git("add", ".")
    git("commit", "-m", "results only")
    assert git("rev-parse", "HEAD") != code_commit
    assert git_state(tmp_path) == {"commit": code_commit, "dirty": False}
    (tmp_path / "src" / "new.py").write_text("y = 1\n")
    assert git_state(tmp_path)["dirty"] is True
    (tmp_path / "src" / "new.py").unlink()
    (tmp_path / "src" / "a.py").write_text("x = 2\n")
    assert git_state(tmp_path)["dirty"] is True
