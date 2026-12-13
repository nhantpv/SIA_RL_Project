import pandas as pd
import pytest

from scripts.failures import FAILURE_COLUMNS, build_failures, main, suggest_category
from src.eval.aggregate import load_eval
from tests.synth import write_synthetic_results


def crashes_at_high(k):
    return {"crashed": k["test_density"] == "high" and not k["shield_test"], "crash_partner": "front"}


def test_suggest_category():
    assert suggest_category("front", True) == "lane_change_conflict"
    assert suggest_category("front", False) == "rear_end_by_ego"
    assert suggest_category("rear", False) == "hit_from_behind"
    assert suggest_category("side", False) == "side_or_cut_in"
    assert suggest_category("", False) == "side_or_cut_in"


def test_build_failures_keeps_categories_already_filled_in(tmp_path, cfg):
    write_synthetic_results(tmp_path, "smoke", cfg, exps=["E1_P0"], seed_sets=("final",), values=crashes_at_high)
    evals = load_eval(tmp_path, "smoke")
    first = build_failures(evals)
    assert list(first.columns) == FAILURE_COLUMNS and len(first) == (8 + 4) * 4
    assert (first["suggested"] == "rear_end_by_ego").all() and (first["category"] == "").all()
    first.loc[first.index[0], "category"] = "checked on video"
    again = build_failures(evals, existing=first)
    assert len(again) == len(first) and again["category"].tolist().count("checked on video") == 1


def test_cli_preserves_the_user_column_across_reruns(tmp_path, cfg):
    write_synthetic_results(tmp_path, "smoke", cfg, exps=["E1_P0"], seed_sets=("final",), values=crashes_at_high)
    args = ["--scale", "smoke", "--results", str(tmp_path)]
    assert main(args) == 0
    path = tmp_path / "smoke" / "failures.csv"
    table = pd.read_csv(path, keep_default_na=False)
    table.loc[0, "category"] = "checked on video"
    table.to_csv(path, index=False)
    assert main(args) == 0
    assert pd.read_csv(path, keep_default_na=False)["category"].tolist().count("checked on video") == 1


def _labelled_failures(tmp_path, cfg, seed_sets):
    write_synthetic_results(tmp_path, "smoke", cfg, exps=["E1_P0"], seed_sets=seed_sets, values=crashes_at_high)
    args = ["--scale", "smoke", "--results", str(tmp_path)]
    assert main(args) == 0
    path = tmp_path / "smoke" / "failures.csv"
    table = pd.read_csv(path, keep_default_na=False)
    table.loc[0, "category"] = "checked on video"
    table.to_csv(path, index=False)
    return args, path, path.read_bytes()


def test_cli_refuses_a_seed_set_whose_table_would_drop_filled_in_labels(tmp_path, cfg, capsys):
    args, path, before = _labelled_failures(tmp_path, cfg, ("final", "select"))
    capsys.readouterr()
    assert main(args + ["--seed-set", "select"]) != 0
    assert path.read_bytes() == before
    assert capsys.readouterr().out.startswith("1 filled-in")


def test_cli_refuses_to_write_when_there_are_no_evaluations(tmp_path, cfg):
    args, path, before = _labelled_failures(tmp_path, cfg, ("final",))
    assert main(args + ["--seed-set", "calib"]) != 0
    assert path.read_bytes() == before
    empty = tmp_path / "empty"
    assert main(["--scale", "smoke", "--results", str(empty)]) != 0
    assert not (empty / "smoke" / "failures.csv").exists()


def test_cli_rejects_an_unknown_seed_set_without_touching_the_file(tmp_path, cfg):
    args, path, before = _labelled_failures(tmp_path, cfg, ("final",))
    with pytest.raises(SystemExit) as stop:
        main(args + ["--seed-set", "finall"])
    assert stop.value.code != 0
    assert path.read_bytes() == before
