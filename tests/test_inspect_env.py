import json

from scripts.inspect_env import action_semantics, env_snapshot, main


def test_snapshot_documents_the_mdp(cfg):
    s = env_snapshot(cfg)
    assert s["actions"] == {"0": "LANE_LEFT", "1": "IDLE", "2": "LANE_RIGHT", "3": "FASTER", "4": "SLOWER"}
    assert s["target_speeds"] == [20.0, 25.0, 30.0]
    assert s["observation_shape"] == [5, 5]
    assert s["observation_see_behind"] is False
    assert (s["config"]["policy_frequency"], s["config"]["simulation_frequency"], s["config"]["duration"]) == (1, 15, 40)
    assert s["config"]["offroad_terminal"] is False
    assert set(s["versions"]) == {"python", "highway_env", "gymnasium", "torch", "numpy"}


def test_action_semantics_match_the_spec(cfg):
    sem = action_semantics(cfg)
    assert all(s["lane"] == 1 and s["target_speed"] == 25.0 for s in sem["IDLE"])
    assert sem["FASTER"][0]["target_speed"] == 30.0 and sem["FASTER"][2]["speed"] > 29.0
    assert [s["target_speed"] for s in sem["FASTER_x2"]] == [30.0, 30.0]
    assert [s["target_speed"] for s in sem["SLOWER_x2"]] == [20.0, 20.0]
    assert sem["FASTER_then_SLOWER"][-1]["target_speed"] == 25.0
    assert sem["LANE_LEFT"][0]["target_lane"] == 0 and sem["LANE_LEFT"][2]["lane"] == 0
    assert sem["LANE_RIGHT"][0]["target_lane"] == 2 and sem["LANE_RIGHT"][1]["target_lane"] == 3
    assert sem["LANE_RIGHT"][2]["lane"] == 3
    assert all(s["lane"] == 0 and s["target_lane"] == 0 for s in sem["LANE_LEFT_at_left_edge"])
    assert all(s["lane"] == 3 and s["target_lane"] == 3 for s in sem["LANE_RIGHT_at_right_edge"])


def test_cli_writes_both_files(tmp_path):
    main(["--out", str(tmp_path)])
    assert json.loads((tmp_path / "env_config.json").read_text())["target_speeds"] == [20.0, 25.0, 30.0]
    assert "IDLE" in json.loads((tmp_path / "action_semantics.json").read_text())
