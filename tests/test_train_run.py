import copy
import dataclasses
import json
import os
import random
import subprocess
from pathlib import Path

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


def weights(path):
    return torch.load(path, weights_only=True)


def assert_same_weights(a, b):
    wa, wb = weights(a), weights(b)
    assert wa.keys() == wb.keys()
    for net in wa:
        assert wa[net].keys() == wb[net].keys()
        for k in wa[net]:
            assert torch.equal(wa[net][k], wb[net][k]), (net, k)


def assert_same_results(a, b):
    assert (a / "train_episodes.csv").read_text() == (b / "train_episodes.csv").read_text()
    ca, cb = (pd.read_csv(p / "curve.csv").drop(columns="infer_ms") for p in (a, b))
    pd.testing.assert_frame_equal(ca, cb)
    assert_same_weights(a / "model.pt", b / "model.pt")
    snaps = sorted(p.name for p in (a / "snapshots").glob("*.pt"))
    assert snaps == sorted(p.name for p in (b / "snapshots").glob("*.pt"))
    for name in snaps:
        assert_same_weights(a / "snapshots" / name, b / "snapshots" / name)


def with_scale(cfg, **changes):
    return dataclasses.replace(cfg, scales={**cfg.scales, "test": dataclasses.replace(cfg.scales["test"], **changes)})


def with_ddqn(cfg, **params):
    algos = copy.deepcopy(cfg.algos)
    algos["ddqn"]["default"].update(params)
    return dataclasses.replace(cfg, algos=algos)


RESUMED = [RUN, RunSpec("ppo", "default", "medium", "none", "default", "kinematics", 0),
           RunSpec("ppo", "default", "mixed", "shield", "default", "kinematics", 0),
           RunSpec("ddqn", "C", "mixed", "shield_pen", "default", "kinematics", 0)]


@pytest.mark.parametrize("run", RESUMED, ids=lambda r: r.run_id)
def test_interrupted_run_resumes_and_matches_an_uninterrupted_one(tiny_cfg, tmp_path, clean_git, capsys, run):
    cfg = with_scale(tiny_cfg, snapshot_steps=(120,))   # written before the crash at 150, rewritten after resuming
    ref = train_run(run, "test", cfg, tmp_path / "ref")
    d = interrupt(run, cfg, tmp_path / "cut")
    assert (d / "checkpoint.pt").exists() and (d / "snapshots" / "step_120.pt").exists() and not is_done(d)
    random.seed(123)            # a fresh process starts with other global random states
    np.random.seed(123)
    torch.manual_seed(123)
    capsys.readouterr()
    train_run(run, "test", cfg, tmp_path / "cut")
    assert f"resuming {run.run_id} from step 100" in capsys.readouterr().out
    assert_same_results(ref, d)
    assert json.loads((d / "timing.json").read_text())["resumes"] == 1
    assert {p.name for p in d.iterdir()} == FILES | {"snapshots"}


WITH_TTC = RunSpec("ddqn", "C", "medium", "none", "default", "kinematics", 0)


@pytest.mark.parametrize("change", ["commit", "dirty_now", "config", "versions"])
def test_checkpoint_of_other_code_or_configuration_is_refused_and_kept(tiny_cfg, tmp_path, monkeypatch, change):
    monkeypatch.setattr(train_mod, "git_state", lambda: dict(CLEAN))
    d = interrupt(WITH_TTC, tiny_cfg, tmp_path)
    saved = (d / "checkpoint.pt").read_bytes()
    now, cfg = dict(CLEAN), tiny_cfg
    if change == "commit":
        now["commit"] = "b" * 40
    if change == "dirty_now":
        now["dirty"] = True
    if change == "config":
        cfg = dataclasses.replace(tiny_cfg, ttc_threshold=3.0)
    if change == "versions":
        monkeypatch.setattr(train_mod, "library_versions", lambda: {**library_versions(), "torch": "0.0"})
    monkeypatch.setattr(train_mod, "git_state", lambda: dict(now))
    with pytest.raises(ValueError, match=f"cannot resume {WITH_TTC.run_id}"):
        train_run(WITH_TTC, "test", cfg, tmp_path)
    assert (d / "checkpoint.pt").read_bytes() == saved and not is_done(d)


@pytest.mark.parametrize("start", [dict(CLEAN, dirty=True), dict(CLEAN, commit="unknown")], ids=["dirty", "unknown"])
def test_run_started_on_uncommitted_code_saves_no_checkpoint_and_restarts(tiny_cfg, tmp_path, monkeypatch, capsys,
                                                                         start):
    monkeypatch.setattr(train_mod, "git_state", lambda: dict(start))
    d = interrupt(WITH_TTC, tiny_cfg, tmp_path)
    assert not (d / "checkpoint.pt").exists()
    assert f"warning: {WITH_TTC.run_id}" in capsys.readouterr().out
    monkeypatch.setattr(train_mod, "git_state", lambda: dict(CLEAN))
    train_run(WITH_TTC, "test", tiny_cfg, tmp_path)
    assert is_done(d) and json.loads((d / "timing.json").read_text())["resumes"] == 0


def test_unreadable_checkpoint_is_refused_and_kept(tiny_cfg, tmp_path, clean_git):
    d = interrupt(RUN, tiny_cfg, tmp_path)
    (d / "checkpoint.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="cannot be read"):
        train_run(RUN, "test", tiny_cfg, tmp_path)
    assert (d / "checkpoint.pt").read_bytes() == b"not a checkpoint" and not is_done(d)


def test_crash_while_writing_a_checkpoint_resumes_from_the_one_before(tiny_cfg, tmp_path, clean_git, capsys):
    cfg = with_scale(tiny_cfg, curve_points=4)          # checkpoints at steps 50, 100 and 150
    ref = train_run(RUN, "test", cfg, tmp_path / "ref")
    real_fsync, calls = os.fsync, []

    def half_written(fd):
        calls.append(fd)
        if len(calls) == 2:     # the step-100 checkpoint: half of it reaches the disk, then the machine goes down
            os.ftruncate(fd, os.fstat(fd).st_size // 2)
            raise Crash
        real_fsync(fd)

    with pytest.MonkeyPatch.context() as m:
        m.setattr(train_mod.os, "fsync", half_written)
        with pytest.raises(Crash):
            train_run(RUN, "test", cfg, tmp_path / "cut")
    d = run_dir(tmp_path / "cut", "test", RUN.run_id)
    assert (d / "checkpoint.pt.tmp").exists() and (d / "checkpoint.pt").exists()
    capsys.readouterr()
    train_run(RUN, "test", cfg, tmp_path / "cut")
    assert f"resuming {RUN.run_id} from step 50" in capsys.readouterr().out
    assert_same_results(ref, d)
    assert {p.name for p in d.iterdir()} == FILES


@pytest.mark.parametrize("failing", ["save", "cleanup"])
def test_a_failed_checkpoint_file_operation_does_not_stop_the_run(tiny_cfg, tmp_path, clean_git, no_wait,
                                                                  monkeypatch, capsys, failing):
    """Antivirus or the indexer holding a fresh file, or a full disk: the run goes on without that checkpoint."""
    def refuse(*args, **kwargs):
        raise PermissionError(13, "The process cannot access the file because it is being used")

    if failing == "save":
        real_replace = train_mod.os.replace

        def refuse_checkpoint(src, dst, *args, **kwargs):
            if Path(dst).name == "checkpoint.pt":
                refuse()
            return real_replace(src, dst, *args, **kwargs)

        monkeypatch.setattr(train_mod.os, "replace", refuse_checkpoint)
    else:
        monkeypatch.setattr(train_mod.Path, "unlink", refuse)
    d = train_run(RUN, "test", tiny_cfg, tmp_path)
    assert is_done(d) and (d / "model.pt").exists() and (d / "timing.json").exists()
    assert "warning: " in capsys.readouterr().out


@pytest.fixture
def no_wait(monkeypatch):
    monkeypatch.setattr(train_mod.time, "sleep", lambda s: None)


def refuse_replace(monkeypatch, times, only=""):
    """os.replace fails `times` times (only for targets whose name contains `only`), as a file the antivirus holds."""
    real, failures = os.replace, []

    def replace(src, dst):
        if only in str(dst) and len(failures) < times:
            failures.append(dst)
            raise PermissionError(32, "The process cannot access the file because it is being used")
        return real(src, dst)

    monkeypatch.setattr(train_mod.os, "replace", replace)
    return failures


def test_a_briefly_locked_file_is_written_after_a_few_tries(tiny_cfg, tmp_path, clean_git, no_wait, monkeypatch,
                                                           capsys):
    cfg = with_scale(tiny_cfg, snapshot_steps=(120,))
    failures = refuse_replace(monkeypatch, 3)
    d = train_run(RUN, "test", cfg, tmp_path)
    assert len(failures) == 3 and (d / "snapshots" / "step_120.pt").exists()
    assert "warning" not in capsys.readouterr().out


def test_a_snapshot_that_cannot_be_written_stops_the_run_and_a_rerun_writes_it(tiny_cfg, tmp_path, clean_git,
                                                                              no_wait):
    cfg = with_scale(tiny_cfg, snapshot_steps=(120,))
    ref = train_run(RUN, "test", cfg, tmp_path / "ref")
    with pytest.MonkeyPatch.context() as m:
        refuse_replace(m, 1000, only="step_120")
        with pytest.raises(PermissionError):
            train_run(RUN, "test", cfg, tmp_path / "cut")
    d = run_dir(tmp_path / "cut", "test", RUN.run_id)
    assert (d / "checkpoint.pt").exists() and not is_done(d)
    train_run(RUN, "test", cfg, tmp_path / "cut")
    assert_same_results(ref, d)


def test_refusal_names_what_differs_and_points_away_from_deleting(tiny_cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(train_mod, "git_state", lambda: dict(CLEAN))
    d = interrupt(WITH_TTC, tiny_cfg, tmp_path)
    monkeypatch.setattr(train_mod, "git_state", lambda: dict(CLEAN, commit="b" * 40))
    monkeypatch.setattr(train_mod, "library_versions", lambda: {**library_versions(), "torch": "0.0"})
    with pytest.raises(ValueError) as e:
        train_run(WITH_TTC, "test", tiny_cfg, tmp_path)
    msg = str(e.value)
    assert "a" * 40 in msg and "b" * 40 in msg and "superseded" in msg and "delete" not in msg
    assert train_mod.checkpoint_problem(d, WITH_TTC, "test", tiny_cfg) is not None
    monkeypatch.setattr(train_mod, "git_state", lambda: dict(CLEAN))
    monkeypatch.setattr(train_mod, "library_versions", library_versions)
    assert train_mod.checkpoint_problem(d, WITH_TTC, "test", tiny_cfg) is None
    assert "torch" in train_mod.checkpoint_problem(
        d, WITH_TTC, "test", tiny_cfg, versions={**library_versions(), "torch": "0.0"})


TIMING_RUN = RunSpec("ddqn", "default", "medium", "none", "timing", "kinematics", 0)


def test_timing_run_saves_no_checkpoint_and_trains_again_from_the_start(tiny_cfg, tmp_path, clean_git):
    ref = train_run(TIMING_RUN, "test", tiny_cfg, tmp_path / "ref")
    d = interrupt(TIMING_RUN, tiny_cfg, tmp_path / "cut")
    assert not (d / "checkpoint.pt").exists()
    train_run(TIMING_RUN, "test", tiny_cfg, tmp_path / "cut")
    assert_same_results(ref, d)
    assert json.loads((d / "timing.json").read_text())["resumes"] == 0


@pytest.mark.parametrize("run", RESUMED[:2], ids=lambda r: r.algo)
def test_a_run_of_2n_steps_passes_through_the_run_of_n_steps(tiny_cfg, tmp_path, run):
    """Same seed: the weights at step N and every common curve row equal those of a run that stops at N."""
    cfg = with_ddqn(tiny_cfg, eps_decay_steps=30)
    short = train_run(run, "test", with_scale(cfg, total_steps=100, curve_points=2), tmp_path / "short")
    long = train_run(run, "test", with_scale(cfg, total_steps=200, curve_points=4, snapshot_steps=(100,)),
                     tmp_path / "long")
    assert sorted(p.name for p in (long / "snapshots").iterdir()) == ["step_100.pt"]
    assert_same_weights(short / "model.pt", long / "snapshots" / "step_100.pt")
    cs, cl = (pd.read_csv(p / "curve.csv").drop(columns="infer_ms") for p in (short, long))
    assert list(cs["step"]) == [50, 100] and list(cl["step"]) == [50, 100, 150, 200]
    pd.testing.assert_frame_equal(cs, cl[cl["step"] <= 100])
    es, el = (pd.read_csv(p / "train_episodes.csv") for p in (short, long))
    pd.testing.assert_frame_equal(es, el[el["step"] <= 100])


def test_without_eps_decay_steps_ddqn_depends_on_the_run_length(tiny_cfg, tmp_path):
    short = train_run(RUN, "test", with_scale(tiny_cfg, total_steps=100, curve_points=2), tmp_path / "short")
    long = train_run(RUN, "test", with_scale(tiny_cfg, total_steps=200, curve_points=4), tmp_path / "long")
    cs, cl = (pd.read_csv(p / "curve.csv") for p in (short, long))
    assert list(cs["diag_epsilon"]) != list(cl["diag_epsilon"][:2])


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


def test_final_files_reach_the_disk_before_done_and_the_checkpoint_goes_after(tiny_cfg, tmp_path, clean_git,
                                                                              monkeypatch):
    """A blue screen just after the run ends must not leave DONE beside a half-written model or CSV."""
    d = run_dir(tmp_path, "test", RUN.run_id)
    events, real_write, real_unlink = [], train_mod._write_atomically, Path.unlink

    def write(path, how):
        real_write(path, how)
        events.append(("synced", Path(path).name, (d / "DONE").exists()))

    def unlink(path, *args, **kwargs):
        events.append(("removed", Path(path).name, (d / "DONE").exists()))
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(train_mod, "_write_atomically", write)
    monkeypatch.setattr(Path, "unlink", unlink)
    train_run(RUN, "test", tiny_cfg, tmp_path)
    synced_before_done = {name for kind, name, done in events if kind == "synced" and not done}
    assert {"curve.csv", "train_episodes.csv", "model.pt", "timing.json"} <= synced_before_done
    removed = [(name, done) for kind, name, done in events if kind == "removed" and name.startswith("checkpoint")]
    assert ("checkpoint.pt", True) in removed and all(done for _, done in removed)
    assert {p.name for p in d.iterdir()} == FILES
