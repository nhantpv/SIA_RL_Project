import shutil
import sys

import pytest

import src.train as train_mod
from scripts import evaluate_matrix, run_matrix
from scripts.evaluate_matrix import subjects
from scripts.run_matrix import pending_runs, run_parallel

CFG = ["--config-dir", "tests/fixtures/configs"]
CLEAN = {"commit": "a" * 40, "dirty": False}


@pytest.fixture(autouse=True)
def clean_tree(monkeypatch):
    """run_matrix refuses uncommitted code; these tests must not depend on the state of the developer's tree."""
    monkeypatch.setattr(run_matrix, "git_state", lambda: dict(CLEAN))
    monkeypatch.setattr(train_mod, "git_state", lambda: dict(CLEAN))


def test_run_parallel_returns_exit_codes_and_writes_logs(tmp_path):
    codes = run_parallel(
        [("ok", [sys.executable, "-c", "print('hello')"]),
         ("bad", [sys.executable, "-c", "import sys; print('boom', file=sys.stderr); sys.exit(3)"])],
        jobs=2, log_dir=tmp_path)
    assert codes == {"ok": 0, "bad": 3}
    assert "hello" in (tmp_path / "ok.log").read_text()
    assert "boom" in (tmp_path / "bad.log").read_text()


def test_run_matrix_trains_pending_runs_then_has_nothing_left(tiny_cfg, tmp_path, capsys):
    args = ["--scale", "test", "--exp", "ONE", "--jobs", "2", "--results", str(tmp_path), *CFG]
    assert len(pending_runs(tiny_cfg, ["ONE"], "test", tmp_path)) == 1
    assert run_matrix.main(args) == 0
    assert pending_runs(tiny_cfg, ["ONE"], "test", tmp_path) == []
    assert (tmp_path / "test" / "logs").is_dir()
    capsys.readouterr()
    assert run_matrix.main(args + ["--dry-run"]) == 0
    assert "0 pending, 1 done" in capsys.readouterr().out


def test_exit_code_nonzero_when_a_run_fails(tiny_cfg, tmp_path, capsys):
    args = ["--scale", "nosteps", "--exp", "ONE", "--jobs", "1", "--results", str(tmp_path), *CFG]
    assert run_matrix.main(args) == 1
    assert "FAILED" in capsys.readouterr().out
    assert len(pending_runs(tiny_cfg, ["ONE"], "nosteps", tmp_path)) == 1


def test_evaluate_matrix_covers_baselines_and_finished_runs(tiny_cfg, tmp_path):
    run_matrix.main(["--scale", "test", "--exp", "ONE", "--results", str(tmp_path), *CFG])
    names = subjects(tiny_cfg, "test", tmp_path)
    assert len(names) == 5 and "baseline__random" in names
    assert subjects(tiny_cfg, "test", tmp_path, exps=["E2"]) == [n for n in names if n.startswith("baseline__")]
    assert evaluate_matrix.main(["--scale", "test", "--jobs", "2", "--results", str(tmp_path), *CFG]) == 0
    out = tmp_path / "test" / "eval" / "final"
    assert len(list(out.glob("*.csv"))) == 5 and len(list(out.glob("*.json"))) == 5


def test_force_recomputes_evaluations(tmp_path):
    base = ["--scale", "test", "--exp", "E2", "--jobs", "2", "--results", str(tmp_path), *CFG]
    evaluate_matrix.main(base)
    stale = tmp_path / "test" / "eval" / "final" / "baseline__idle.csv"
    stale.write_text("sentinel")
    evaluate_matrix.main(base)
    assert stale.read_text() == "sentinel"
    evaluate_matrix.main(base + ["--force"])
    assert "sentinel" not in stale.read_text()
    kept = tmp_path / "test" / "superseded" / "eval_final_1" / "baseline__idle.csv"
    assert kept.read_text() == "sentinel"


def test_evaluations_go_stale_when_the_model_or_the_evaluation_config_changes(tmp_path, capsys):
    results = tmp_path / "results"
    run_id = "ddqn__default__medium__none__default__kinematics__s0"
    assert run_matrix.main(["--scale", "test", "--exp", "ONE", "--results", str(results), *CFG]) == 0
    assert evaluate_matrix.main(["--scale", "test", "--jobs", "2", "--results", str(results), *CFG]) == 0
    changed = tmp_path / "configs"
    shutil.copytree("tests/fixtures/configs", changed)
    text = (changed / "env.yaml").read_text(encoding="utf-8")
    (changed / "env.yaml").write_text(text.replace("ttc_emergency: 1.0", "ttc_emergency: 0.8", 1), encoding="utf-8")
    args = ["--scale", "test", "--jobs", "2", "--results", str(results), "--config-dir", str(changed)]
    capsys.readouterr()
    assert evaluate_matrix.main(args) == 1
    out = capsys.readouterr().out
    assert "STALE eval baseline__idle" in out and f"STALE eval {run_id}" in out
    assert evaluate_matrix.main(args + ["--force"]) == 0

    run = results / "test" / "runs" / run_id
    shutil.move(str(run), str(tmp_path / "away"))
    capsys.readouterr()
    assert evaluate_matrix.main(args) == 1
    assert f"STALE eval {run_id}" in capsys.readouterr().out
    shutil.move(str(tmp_path / "away"), str(run))
    (run / "model.pt").write_bytes((run / "model.pt").read_bytes() + b"retrained")
    assert evaluate_matrix.main(args) == 1
    out = capsys.readouterr().out
    assert f"STALE eval {run_id}" in out and "STALE eval baseline__idle" not in out


def test_stale_runs_block_training_and_evaluation(tmp_path, capsys):
    results = tmp_path / "results"
    assert run_matrix.main(["--scale", "test", "--exp", "ONE", "--results", str(results), *CFG]) == 0
    changed = tmp_path / "configs"
    shutil.copytree("tests/fixtures/configs", changed)
    text = (changed / "algos.yaml").read_text(encoding="utf-8")
    assert "lr: 5.0e-4" in text
    (changed / "algos.yaml").write_text(text.replace("lr: 5.0e-4", "lr: 1.0e-3", 1), encoding="utf-8")
    args = ["--scale", "test", "--results", str(results), "--config-dir", str(changed)]
    capsys.readouterr()
    assert run_matrix.main(args + ["--exp", "ONE"]) == 1
    assert "STALE ddqn__default__medium__none__default__kinematics__s0" in capsys.readouterr().out
    assert run_matrix.main(args + ["--exp", "ONE", "--dry-run"]) == 1
    assert evaluate_matrix.main(args) == 1
    assert not (results / "test" / "eval").exists()


@pytest.mark.parametrize("state", [dict(CLEAN, dirty=True), dict(CLEAN, commit="unknown")], ids=["dirty", "unknown"])
def test_training_refuses_uncommitted_code_unless_allowed(tmp_path, monkeypatch, capsys, state):
    monkeypatch.setattr(run_matrix, "git_state", lambda: dict(state))
    args = ["--scale", "test", "--exp", "ONE", "--jobs", "1", "--results", str(tmp_path), *CFG]
    assert run_matrix.main(args) == 1
    assert "no checkpoint" in capsys.readouterr().out and not (tmp_path / "test" / "runs").exists()
    assert run_matrix.main(args + ["--dry-run"]) == 0
    assert run_matrix.main(args + ["--allow-uncommitted"]) == 0


def test_runs_that_cannot_resume_are_listed_before_anything_starts(tiny_cfg, tmp_path, monkeypatch, capsys):
    from src.config import RunSpec
    run = RunSpec.from_run_id("ddqn__default__medium__none__default__kinematics__s0")
    real = train_mod.training_loop

    def loop(*a, on_step_end=None, **k):
        def end(s):
            on_step_end(s)
            if s.step == 150:
                raise KeyboardInterrupt
        return real(*a, on_step_end=end, **k)

    with pytest.MonkeyPatch.context() as m:
        m.setattr(train_mod, "training_loop", loop)
        with pytest.raises(KeyboardInterrupt):
            train_mod.train_run(run, "test", tiny_cfg, tmp_path)
    monkeypatch.setattr(run_matrix, "git_state", lambda: dict(CLEAN, commit="b" * 40))
    monkeypatch.setattr(train_mod, "git_state", lambda: dict(CLEAN, commit="b" * 40))
    args = ["--scale", "test", "--exp", "ONE", "--jobs", "1", "--results", str(tmp_path), *CFG]
    capsys.readouterr()
    assert run_matrix.main(args + ["--dry-run"]) == 1
    out = capsys.readouterr().out
    assert f"CANNOT RESUME {run.run_id}: the code changed" in out and "superseded" in out
    assert run_matrix.main(args) == 1
    assert (tmp_path / "test" / "runs" / run.run_id / "checkpoint.pt").exists()
