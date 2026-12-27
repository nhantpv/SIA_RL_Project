"""Run the episodes of report/shield_control/data again with the batched simulator highway_gpu.

    python simulate.py --highway-gpu <folder> --policy random --density high --episodes 500 --out random.csv
    python simulate.py --highway-gpu <folder> --runs <results/full/runs> --policy ddqn__A ddqn__C --density high --episodes 100 --out ddqn.csv

--policy is "random", "idle" or "slower", or one or more trained policies written <algorithm>__<reward>.
A trained policy needs the model.pt files of its 5 runs, which are not in git. Add --no-shield to switch the shield off
(this is how the files slower_*.csv were made). Episode k uses evaluation seed 5,000,000 + k for every policy.

The simulator runs in exact mode on the CPU, in batches of at most BATCH episodes. highway_gpu has its own copies of the
modules src.*, so this script must not run with the project root on PYTHONPATH.
"""
import argparse
import json
import os
import sys
from pathlib import Path

FIRST_SEED = 5_000_000
BATCH = 100
FIXED = {"idle": 1, "slower": 4}  # index of the action in LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--highway-gpu", type=Path, required=True, help="folder of the highway_gpu repository")
parser.add_argument("--runs", type=Path, help="folder results/full/runs with the model.pt files")
parser.add_argument("--policy", nargs="+", required=True)
parser.add_argument("--density", choices=["low", "medium", "high"], required=True)
parser.add_argument("--episodes", type=int, required=True)
parser.add_argument("--no-shield", action="store_true")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
args.out = args.out.resolve()
args.runs = args.runs.resolve() if args.runs else None
args.highway_gpu = args.highway_gpu.resolve()
sys.path.insert(0, str(args.highway_gpu))
os.chdir(args.highway_gpu)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from hgpu.env import BatchEnv  # noqa: E402
from hgpu.train import _to_record  # noqa: E402
from src.config import RunSpec, load_config  # noqa: E402
from src.envs.make_env import EnvSpec  # noqa: E402
from src.eval.evaluate import episode_columns, episode_row  # noqa: E402
from src.train import make_agent  # noqa: E402

torch.set_num_threads(1)
cfg = load_config()


def rollout(act, seeds):
    """Play one episode per seed; act maps the observations to one action per episode."""
    n = len(seeds)
    env = BatchEnv(cfg, [EnvSpec(args.density, "default", not args.no_shield)] * n, exact=True)
    obs = env.reset(list(seeds))
    records, returns, alive = [[] for _ in seeds], [0.0] * n, [True] * n
    while any(alive):
        obs, reward, terminated, truncated, step = env.step(torch.as_tensor(act(obs), dtype=torch.int64))
        columns = {k: v.tolist() for k, v in step.items()}
        done, reward = (terminated | truncated).tolist(), reward.tolist()
        for i in range(n):
            if alive[i]:
                records[i].append(_to_record(columns, i))
                returns[i] += reward[i]
                alive[i] = not done[i]
    rows = [episode_row(records[i], returns[i], 0.0, int(seeds[i]), cfg) for i in range(n)]
    return pd.DataFrame(rows, columns=episode_columns(cfg))


def baseline(name, seeds):
    if name in FIXED:
        return lambda obs: np.full(len(obs), FIXED[name])
    generators = [np.random.default_rng([0, s]) for s in seeds]
    return lambda obs: np.array([int(g.integers(5)) for g in generators])


def trained(run_id):
    """Greedy policy of a trained run."""
    run = RunSpec.from_run_id(run_id)
    config = json.loads((args.runs / run_id / "config.json").read_text(encoding="utf-8"))
    agent = make_agent(run.algo, 25, 5, config["algo_params"], config["total_steps"], run.seed)
    agent.load(str(args.runs / run_id / "model.pt"))
    network = agent.q_net if hasattr(agent, "q_net") else agent.actor
    return lambda obs: network(obs).argmax(1).detach()


frames = []
for policy in args.policy:
    is_baseline = policy in ("random", *FIXED)
    names = [policy] if is_baseline else [f"{policy}__medium__none__default__kinematics__s{s}" for s in range(5)]
    for name in names:
        for start in range(0, args.episodes, BATCH):
            seeds = [FIRST_SEED + k for k in range(start, min(start + BATCH, args.episodes))]
            frame = rollout(baseline(name, seeds) if is_baseline else trained(name), seeds)
            frames.append(frame.assign(run=name, density=args.density, shield=not args.no_shield))
        print(f"{name}: {args.episodes} episodes done", flush=True)
# The return on the training reward and the decision time are not measured here.
pd.concat(frames).drop(columns=["return_train", "infer_ms"]).to_csv(args.out, index=False)
