import shutil

import pandas as pd

from scripts.calibrate import density_table, main, reach_count, shield_table, throughput_table, trim_table
from tests.helpers import scene

FIXTURE = "tests/fixtures/configs"


def test_reach_count():
    road, ego = scene(ego_x=100, others=[(150, 20, 0), (290, 20, 2), (320, 20, 1), (40, 20, 3)])
    assert reach_count(road, ego) == 3


def test_density_table(tiny_cfg):
    df = density_table(tiny_cfg, levels=[(0.5, 6), (2.0, 6)], n_episodes=2)
    assert list(df.columns) == ["vehicles_density", "vehicles_count", "baseline", "episodes", "collision_rate",
                                "mean_speed", "mean_front_gap", "min_ttc_q05", "min_ttc_q25", "min_ttc_q50",
                                "near_rate", "max_reach"]
    assert len(df) == 2 * 4 and (df["episodes"] == 2).all()
    assert df["collision_rate"].between(0, 1).all()
    assert (df.loc[df["baseline"] == "slower", "mean_speed"] < 25).all()
    assert (df["max_reach"] <= 6).all()


def test_trim_table_compares_the_same_seeds(tiny_cfg):
    df = trim_table(tiny_cfg, level=(1.0, 12), trimmed_count=12, n_episodes=2)
    assert set(df["subject"]) == {"baseline__ttc_rule", "baseline__random"}
    assert (df["same_crash"] == 1.0).all() and (df["same_steps"] == 1.0).all()
    assert (df["max_abs_speed_diff"] == 0).all() and (df["max_abs_progress_diff"] == 0).all()
    assert (df["sps_full"] > 0).all()


def test_shield_table(tiny_cfg):
    df = shield_table(tiny_cfg, variants=["S0", "S1"], n_episodes=2)
    assert len(df) == 3 * 2 * 3 and set(df["variant"]) == {"off", "S0", "S1"}
    assert (df.loc[df["variant"] == "off", "intervention_rate"] == 0).all()
    assert (df["ttc_threshold"] == 2.0).all()


def test_cli_appends_rows_for_each_shield_setting(tmp_path):
    args = ["shield", "--variants", "S0", "--episodes", "1", "--config-dir", FIXTURE, "--out", str(tmp_path)]
    assert main(args) == 0
    assert main(args + ["--ttc-threshold", "3.0"]) == 0
    assert set(pd.read_csv(tmp_path / "k2_shield.csv")["ttc_threshold"]) == {2.0, 3.0}


def test_cli_shield_rows_keep_the_headway_thresholds_of_the_config(tmp_path):
    shutil.copytree(FIXTURE, tmp_path / "c")
    env = tmp_path / "c" / "env.yaml"
    text = env.read_text(encoding="utf-8")
    env.write_text(text.replace("  min_gap: 10.0", "  min_gap: 10.0\n  thw_faster: 2.0\n  thw_emergency: 1.0", 1),
                   encoding="utf-8")
    args = ["shield", "--variants", "S0", "--episodes", "1", "--config-dir", str(tmp_path / "c"), "--out", str(tmp_path)]
    assert main(args + ["--ttc-threshold", "3.0"]) == 0
    df = pd.read_csv(tmp_path / "k2_shield.csv")
    assert (df["thw_faster"] == 2.0).all() and (df["thw_emergency"] == 1.0).all()


def test_throughput_table():
    df = throughput_table(jobs_list=[1, 2], steps=30, config_dir=FIXTURE)
    assert list(df["jobs"]) == [1, 2]
    assert (df["steps_per_second_total"] > 0).all()
