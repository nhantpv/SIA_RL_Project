import shutil

import pytest

from src.config import RunSpec, expand, expand_many, load_config
from src.envs.shield import ShieldConfig


def test_values_from_spec(cfg):
    assert cfg.ttc_threshold == 2.0
    assert cfg.ttc_extra_thresholds == (1.5, 3.0)
    assert cfg.thresholds == (1.5, 2.0, 3.0)
    assert cfg.shield == ShieldConfig("S0", 2.0, 1.0, 10.0)
    assert cfg.intervention_penalty == 0.1
    assert cfg.densities["medium"] == {"vehicles_density": 1.0, "vehicles_count": 50}
    assert dict(cfg.rewards["B"].weights) == {"speed": 0.3, "collision": -5.0, "ttc": -0.5, "lane_change": -0.1}
    assert cfg.rewards["A"].normalize == "affine01"
    assert cfg.rewards["default"].kind == "env"
    assert cfg.algo_params("ddqn", "default")["lr"] == 5e-4
    assert cfg.algo_params("ddqn", "gamma0.99") == {**cfg.algo_params("ddqn", "default"), "gamma": 0.99}
    assert cfg.algo_params("ppo", "clip0.1")["clip"] == 0.1
    assert cfg.scales["full"].total_steps is None
    assert cfg.decision_rule == "paired_diff"


def test_env_config_merges_density_and_observation(cfg):
    c = cfg.env_config("high")
    assert (c["vehicles_density"], c["vehicles_count"], c["duration"]) == (1.5, 70, 40)
    assert c["observation"]["type"] == "Kinematics"
    assert cfg.env_config("medium", "occupancy")["observation"]["type"] == "OccupancyGrid"


def test_run_id_roundtrip():
    r = RunSpec("ddqn", "C_wc0.5", "medium", "none", "default", "kinematics", 0)
    assert r.run_id == "ddqn__C_wc0.5__medium__none__default__kinematics__s0"
    assert RunSpec.from_run_id(r.run_id) == r


def test_experiment_sizes_match_the_spec(cfg):
    assert len(expand(cfg, "E1", "full")) == 40
    assert len(expand(cfg, "E1_P0", "full")) == 20
    assert set(expand(cfg, "E1_P0", "full")) | set(expand(cfg, "E1_P1", "full")) == set(expand(cfg, "E1", "full"))
    assert len(expand_many(cfg, ["E1", "E2", "E3b", "E4b", "E5"], "full")) == 120
    assert len(expand(cfg, "E3c", "full")) == 20
    assert len(expand(cfg, "E6", "full")) == 3
    assert len(expand(cfg, "TIMING", "full")) == 2


def test_eval_seed_sets_never_overlap(cfg):
    sets = [set(cfg.eval_seeds(s, 500)) for s in ("final", "curve", "select", "calib")]
    assert len(set().union(*sets)) == 4 * 500
    assert min(set().union(*sets)) >= 1_000_000
    assert cfg.eval_seeds("final", 3) == [1_000_000, 1_000_001, 1_000_002]


@pytest.mark.parametrize("file,old,new", [
    ("rewards.yaml", "lane_change: -0.1", "lane_chnage: -0.1"),
    ("rewards.yaml", "normalize: affine01", "normalize: affine"),
    ("experiments.yaml", "rewards: [default, A, B, C]", "rewards: [default, A, B, Z]"),
    ("algos.yaml", "gamma0.99", "gamma0.99__x"),
    ("env.yaml", "variant: S0", "variant: S9"),
    ("algos.yaml", "lr1e-4: {lr: 1.0e-4}", "lr1e-4: {learning_rate: 1.0e-4}"),
    ("experiments.yaml", "rewards: [C], densities: [mixed]", "rewards: [C], density: [mixed]"),
    ("env.yaml", "high: {vehicles_density: 1.5", "high: {vehicle_density: 1.5"),
    ("env.yaml", "ttc_extra_thresholds:", "ttc_extra_threshold:"),
    ("rewards.yaml", "  weights:", "  weight:"),
])
def test_load_config_rejects_unknown_names(tmp_path, file, old, new):
    shutil.copytree("tests/fixtures/configs_spec", tmp_path / "c")
    path = tmp_path / "c" / file
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(tmp_path / "c")


def test_shield_headway_thresholds_default_to_off_and_load_when_given(tmp_path, cfg):
    assert (cfg.shield.thw_faster, cfg.shield.thw_emergency) == (0.0, 0.0)
    shutil.copytree("tests/fixtures/configs_spec", tmp_path / "c")
    path = tmp_path / "c" / "env.yaml"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("  min_gap: 10.0", "  min_gap: 10.0\n  thw_faster: 2.0\n  thw_emergency: 1.0", 1),
                    encoding="utf-8")
    shield = load_config(tmp_path / "c").shield
    assert (shield.thw_faster, shield.thw_emergency) == (2.0, 1.0)


def test_live_configs_are_valid(live_cfg):
    for scale in live_cfg.scales:
        for exp in live_cfg.experiments:
            assert expand(live_cfg, exp, scale)


def _spec_copy(tmp_path, file, old, new):
    shutil.copytree("tests/fixtures/configs_spec", tmp_path / "c")
    path = tmp_path / "c" / file
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    return tmp_path / "c"


def test_ddqn_variants_may_set_the_optional_schedule_and_update_keys(tmp_path, cfg):
    assert "eps_decay_steps" not in cfg.algo_params("ddqn", "default")
    c = load_config(_spec_copy(tmp_path / "ok", "algos.yaml", "    timing: {}\n",
                               "    timing: {}\n    cand: {eps_decay_steps: 30000, updates_per_step: 2}\n"))
    params = c.algo_params("ddqn", "cand")
    assert (params["eps_decay_steps"], params["updates_per_step"], params["lr"]) == (30000, 2, 5e-4)


@pytest.mark.parametrize("variant", ["{updates_per_step: 0}", "{updates_per_step: 1.5}", "{eps_decay_steps: -1}",
                                     "{eps_decay_steps: 0.3}"])
def test_ddqn_optional_keys_must_be_whole_numbers_in_range(tmp_path, variant):
    with pytest.raises(ValueError):
        load_config(_spec_copy(tmp_path, "algos.yaml", "    timing: {}\n", f"    timing: {{}}\n    cand: {variant}\n"))


def test_ppo_variants_may_not_set_the_ddqn_only_keys(tmp_path):
    with pytest.raises(ValueError):
        load_config(_spec_copy(tmp_path, "algos.yaml", "    clip0.3: {clip: 0.3}",
                               "    clip0.3: {clip: 0.3}\n    cand: {updates_per_step: 2}"))


def test_scale_snapshot_steps_are_optional_and_fall_inside_the_run(tmp_path, cfg):
    assert cfg.scales["smoke"].snapshot_steps == ()
    old = "smoke: {total_steps: 2000,"
    c = load_config(_spec_copy(tmp_path / "ok", "experiments.yaml", old, old + " snapshot_steps: [500, 1000],"))
    assert c.scales["smoke"].snapshot_steps == (500, 1000)
    for i, bad in enumerate(["[0]", "[2000]", "[3000]", "[1000, 500]", "[500, 500]"]):
        with pytest.raises(ValueError):
            load_config(_spec_copy(tmp_path / str(i), "experiments.yaml", old, f"{old} snapshot_steps: {bad},"))


@pytest.mark.parametrize("old,new", [
    ("    max_grad_norm: 10.0\n", "    max_grad_norm: 10.0\n    update_per_step: 4\n"),     # ddqn typo
    ("    max_grad_norm: 10.0\n", "    max_grad_norm: 10.0\n    eps_decay_step: 30000\n"),  # ddqn typo
    ("    vf_coef: 0.5\n", "    vf_coef: 0.5\n    vf_coeff: 0.5\n"),                          # ppo unknown key
    ("    target_update: 500\n", ""),                                                         # ddqn key missing
    ("    lam: 0.95\n", ""),                                                                  # ppo key missing
])
def test_algorithm_defaults_must_hold_exactly_the_known_keys(tmp_path, old, new):
    with pytest.raises(ValueError):
        load_config(_spec_copy(tmp_path, "algos.yaml", old, new))


@pytest.mark.parametrize("config_dir", ["configs", "tests/fixtures/configs", "tests/fixtures/configs_spec",
                                        "results/calib/configs", "results/calib_long/configs",
                                        "results/calib_T/configs"])
def test_current_and_archived_configurations_still_load(config_dir):
    assert load_config(config_dir).algos["ddqn"]["default"]["lr"] > 0


@pytest.mark.parametrize("old,new", [
    ("    normalize: true\n", "    normalize: true\n    see_behnd: true\n"),             # observation typo
    ("  occupancy:\n    type: OccupancyGrid\n", "  occupancy:\n    type: OccupancyGrid\n    grid_sise: [10, 10]\n"),
    ("action: {type: DiscreteMetaAction}", "action: {type: DiscreteMetaAction, target_speed: [20, 25, 30]}"),
])
def test_observation_and_action_settings_must_be_ones_highway_env_reads(tmp_path, old, new):
    with pytest.raises(ValueError):
        load_config(_spec_copy(tmp_path, "env.yaml", old, new))
