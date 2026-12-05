import json

from scripts.make_figures import ITEMS, build_all, main
from tests.synth import write_synthetic_results

HEADER = ("subject,kind,algo,reward,test_density,shield_test,eval_seed,steps,crash_partner,"
          "crash_lane_change,last_actions,suggested,category\n")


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


def test_make_figures_on_an_empty_results_folder(tmp_path, cfg):
    manifest = build_all("smoke", cfg, tmp_path / "results", tmp_path / "figures")
    assert set(manifest["produced"]) == {"F0", "T5", "T6", "H"}
    assert set(manifest["produced"]) | set(manifest["skipped"]) == set(ITEMS)
