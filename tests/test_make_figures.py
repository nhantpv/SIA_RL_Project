import json

import pandas as pd
import pytest

import scripts.make_figures as make_figures
from scripts.make_figures import ITEMS, build_all, main
from tests.synth import write_synthetic_results

HEADER = ("subject,kind,algo,reward,test_density,shield_test,eval_seed,steps,crash_partner,"
          "crash_lane_change,last_actions,suggested,category\n")


LEVELS = {"ttc_rule": 29.5, "idle": 23.0}


@pytest.fixture(autouse=True)
def measured_levels(monkeypatch):
    """T3's levels come from simulating two baselines; here they are fixed numbers, and the calls are counted."""
    calls = []

    def fake(cfg, scale):
        calls.append(scale)
        return dict(LEVELS)

    monkeypatch.setattr(make_figures, "curve_levels", fake)
    return calls


def test_t3_levels_are_measured_once_and_kept_beside_the_results(tmp_path, cfg, measured_levels):
    results, out = tmp_path / "results", tmp_path / "figures"
    write_synthetic_results(results, "smoke", cfg, exps=["E1_P0"], seed_sets=("final",))
    build_all("smoke", cfg, results, out)
    build_all("smoke", cfg, results, out)
    assert measured_levels == ["smoke"]
    stored = json.loads((results / "smoke" / "curve_levels.json").read_text())
    assert stored["levels"] == LEVELS and stored["curve_episodes"] == cfg.scales["smoke"].curve_episodes
    three = pd.read_csv(out / "smoke" / "T3.csv")
    assert (three["level_ttc_rule"] == 29.5).all() and (three["level_idle"] == 23.0).all()


def test_make_figures_with_full_results(tmp_path, cfg):
    results, out = tmp_path / "results", tmp_path / "figures"
    write_synthetic_results(results, "smoke", cfg, exps=["E1", "E2", "E3b", "E4b", "E5", "TIMING"])
    (results / "smoke" / "failures.csv").write_text(HEADER)
    manifest = build_all("smoke", cfg, results, out)
    assert manifest["skipped"] == {} and set(manifest["produced"]) == set(ITEMS)
    assert manifest["commits"] == {"train": ["a" * 40], "eval": ["a" * 40]}
    for i in range(9):
        assert (out / "smoke" / f"F{i}.png").stat().st_size > 0
    for name in [f"T{i}" for i in range(7)] + ["H_verdicts", "H1a", "H1b", "H2", "H3a", "H3b", "Q4", "E4b"]:
        assert (out / "smoke" / f"{name}.csv").exists() and (out / "smoke" / f"{name}.md").exists()
    assert json.loads((out / "smoke" / "MANIFEST.json").read_text()) == manifest


def test_make_figures_with_partial_results(tmp_path, cfg, capsys):
    results, out = tmp_path / "results", tmp_path / "figures"
    write_synthetic_results(results, "smoke", cfg, exps=["E1_P0"], seed_sets=("final",))
    manifest = build_all("smoke", cfg, results, out)
    assert {"F0", "F1", "F2", "F4", "T1", "T2", "T5", "T6", "H"} <= set(manifest["produced"])
    assert {"F7", "T0", "T4"} <= set(manifest["skipped"])
    assert all(isinstance(reason, str) and reason for reason in manifest["skipped"].values())
    args = ["--scale", "smoke", "--results", str(results), "--out", str(out),
            "--config-dir", "tests/fixtures/configs_spec"]
    assert main(args) == 0
    assert "skipped" in capsys.readouterr().out.lower()
    assert main(args + ["--require-all"]) == 1


def test_make_figures_leaves_out_stale_evaluations(tmp_path, cfg, capsys):
    results, out = tmp_path / "results", tmp_path / "figures"
    write_synthetic_results(results, "smoke", cfg, exps=["E1_P0"], seed_sets=("final",))
    meta_path = results / "smoke" / "eval" / "final" / "baseline__random.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["fingerprint"]["n_episodes"] += 1
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    manifest = build_all("smoke", cfg, results, out)
    assert manifest["stale_evaluations"] == {"final": ["baseline__random"]}
    assert main(["--scale", "smoke", "--results", str(results), "--out", str(out),
                 "--config-dir", "tests/fixtures/configs_spec"]) == 0
    printed = capsys.readouterr().out
    assert "WARNING" in printed and "baseline__random" in printed


def _evaluated_without_its_model(results, n_episodes_shift=0):
    """A finished run evaluated with a model file that is no longer there: model.pt is not kept in git."""
    folder = results / "smoke" / "eval" / "final"
    meta_path = sorted(p for p in folder.glob("*.json") if not p.stem.startswith("baseline__"))[0]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["fingerprint"]["model"] = "0" * 64
    meta["fingerprint"]["n_episodes"] += n_episodes_shift
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    assert not (results / "smoke" / "runs" / meta_path.stem / "model.pt").exists()
    return meta_path.stem


def test_an_evaluation_whose_model_file_is_missing_is_checked_on_its_configuration(tmp_path, cfg, capsys):
    import src.eval.subject as subject_module

    results, out = tmp_path / "results", tmp_path / "figures"
    write_synthetic_results(results, "smoke", cfg, exps=["E1_P0"], seed_sets=("final",))
    subject = _evaluated_without_its_model(results)
    assert subject_module.stale_evaluations("smoke", "final", cfg, results) == []
    assert subject_module.unchecked_models("smoke", "final", results) == [subject]
    manifest = build_all("smoke", cfg, results, out)
    assert manifest["stale_evaluations"] == {}
    assert manifest["unchecked_models"] == {"final": [subject]}
    assert main(["--scale", "smoke", "--results", str(results), "--out", str(out),
                 "--config-dir", "tests/fixtures/configs_spec"]) == 0
    printed = capsys.readouterr().out
    assert "NOTE" in printed and "model.pt" in printed and "left out" not in printed


def test_an_evaluation_whose_model_file_is_missing_still_goes_stale_when_its_configuration_changes(tmp_path, cfg):
    import src.eval.subject as subject_module

    results = tmp_path / "results"
    write_synthetic_results(results, "smoke", cfg, exps=["E1_P0"], seed_sets=("final",))
    subject = _evaluated_without_its_model(results, n_episodes_shift=1)
    assert subject_module.stale_evaluations("smoke", "final", cfg, results) == [subject]


def test_make_figures_on_an_empty_results_folder(tmp_path, cfg):
    manifest = build_all("smoke", cfg, tmp_path / "results", tmp_path / "figures")
    assert set(manifest["produced"]) == {"F0", "T5", "T6", "H"}
    assert set(manifest["produced"]) | set(manifest["skipped"]) == set(ITEMS)
