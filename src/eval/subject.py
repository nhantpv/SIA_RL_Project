"""Final evaluation of one subject (a trained run or a baseline) at every test density, with and without shield."""
import argparse
import json
from pathlib import Path
from typing import Sequence

import pandas as pd
import torch

from src.agents.baselines import BASELINES, Policy, make_baseline
from src.config import ProjectConfig, RunSpec, load_config
from src.envs.make_env import EnvSpec, make_env
from src.eval.evaluate import evaluate
from src.provenance import git_state, library_versions
from src.train import is_done, make_agent, run_dir

BASELINE_PREFIX = "baseline__"
TEST_DENSITIES = ("low", "medium", "high")


def baseline_subjects() -> list[str]:
    return [BASELINE_PREFIX + name for name in BASELINES]


def eval_path(results_root: Path, scale: str, seed_set: str, subject: str) -> Path:
    return Path(results_root) / scale / "eval" / seed_set / f"{subject}.csv"


def load_policy(subject: str, scale: str, cfg: ProjectConfig, results_root: Path) -> tuple[Policy, str, str]:
    """Return (policy, reward name, observation name) for a baseline or a finished run."""
    if subject.startswith(BASELINE_PREFIX):
        return make_baseline(subject[len(BASELINE_PREFIX):], cfg, seed=0), "default", "kinematics"
    run = RunSpec.from_run_id(subject)
    d = run_dir(results_root, scale, subject)
    if not is_done(d):
        raise FileNotFoundError(f"run {subject} has not finished training in {d}")
    stored = json.loads((d / "config.json").read_text(encoding="utf-8"))
    env = make_env(EnvSpec("medium", "default", False, run.obs), cfg)
    obs_dim, n_actions = env.observation_space.shape[0], env.action_space.n
    env.close()
    agent = make_agent(run.algo, obs_dim, n_actions, stored["algo_params"], stored["total_steps"], run.seed)
    agent.load(d / "model.pt")
    return (lambda obs, _env: agent.greedy(obs)), run.reward, run.obs


def evaluate_subject(subject: str, scale: str, seed_set: str, cfg: ProjectConfig,
                     results_root: Path = Path("results")) -> Path:
    path = eval_path(results_root, scale, seed_set, subject)
    meta_path = path.with_suffix(".json")
    if meta_path.exists():
        return path
    torch.set_num_threads(1)
    policy, reward, obs = load_policy(subject, scale, cfg, results_root)
    n = cfg.scales[scale].eval_episodes
    seeds = cfg.eval_seeds(seed_set, n)
    frames = []
    for density in TEST_DENSITIES:
        for shield in (False, True):
            df = evaluate(policy, EnvSpec(density, reward, shield, obs), cfg, seeds)
            df.insert(0, "shield_test", shield)
            df.insert(0, "test_density", density)
            df.insert(0, "subject", subject)
            frames.append(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)
    state = git_state()
    meta = {"subject": subject, "seed_set": seed_set, "n_episodes": n, "git_commit": state["commit"],
            "git_dirty": state["dirty"], "versions": library_versions()}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate one subject.")
    parser.add_argument("--scale", required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--seed-set", default="final", choices=["final", "select", "calib"])
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--results", default="results")
    args = parser.parse_args(argv)
    evaluate_subject(args.subject, args.scale, args.seed_set, load_config(args.config_dir), Path(args.results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
