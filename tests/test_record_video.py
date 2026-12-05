import pandas as pd
import pytest

from src.eval.subject import evaluate_subject
from src.record_video import pick_episodes, replay_episode


def test_replay_reproduces_the_evaluated_episode(tiny_cfg, tmp_path):
    table = pd.read_csv(evaluate_subject("baseline__random", "test", "final", tiny_cfg, tmp_path))
    row = table[(table["test_density"] == "high") & ~table["shield_test"]].iloc[1]
    again = replay_episode("baseline__random", "test", "high", False, int(row["eval_seed"]), tiny_cfg, tmp_path)
    assert again["steps"] == row["steps"] and again["crashed"] == row["crashed"]
    assert again["last_actions"] == row["last_actions"]
    assert again["progress"] == pytest.approx(row["progress"])


def test_video_file_is_written(tiny_cfg, tmp_path):
    evaluate_subject("baseline__idle", "test", "final", tiny_cfg, tmp_path)
    replay_episode("baseline__idle", "test", "medium", True, 1_000_000, tiny_cfg, tmp_path,
                   video_dir=tmp_path / "videos")
    files = list((tmp_path / "videos").glob("*.mp4"))
    assert [f.name for f in files] == ["baseline__idle__medium__shield1__seed1000000.mp4"]
    assert files[0].stat().st_size > 0


def test_pick_episodes():
    evals = pd.DataFrame({"test_density": ["high"] * 4 + ["low"], "shield_test": [False] * 5,
                          "eval_seed": [1, 2, 3, 4, 5], "crashed": [True, False, True, False, False],
                          "progress": [100.0, 900.0, 300.0, 950.0, 990.0]})
    assert pick_episodes(evals, "high", False) == {"crashes": [1, 3], "good": 4}
    assert pick_episodes(evals, "low", True) == {"crashes": [], "good": None}
