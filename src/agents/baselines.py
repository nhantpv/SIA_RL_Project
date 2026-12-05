"""Baseline policies: random, always IDLE, always SLOWER and the TTC rule (spec Section 9)."""
from typing import Callable

import gymnasium as gym
import numpy as np

from src.config import ProjectConfig
from src.envs.record import FASTER, IDLE, SLOWER
from src.envs.ttc import front_neighbor

Policy = Callable[[np.ndarray, gym.Env], int]
BASELINES = ("random", "idle", "slower", "ttc_rule")


class RandomPolicy:
    def __init__(self, seed: int):
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset(self, episode_seed: int) -> None:
        self.rng = np.random.default_rng([self.seed, episode_seed])

    def __call__(self, obs, env) -> int:
        return int(self.rng.integers(5))


def make_baseline(name: str, cfg: ProjectConfig, seed: int = 0) -> Policy:
    if name == "random":
        return RandomPolicy(seed)
    if name == "idle":
        return lambda obs, env: IDLE
    if name == "slower":
        return lambda obs, env: SLOWER
    if name == "ttc_rule":
        def ttc_rule(obs, env) -> int:
            ttc = front_neighbor(env.unwrapped.road, env.unwrapped.vehicle).ttc
            if ttc < cfg.ttc_threshold:
                return SLOWER
            if ttc > 2 * cfg.ttc_threshold:
                return FASTER
            return IDLE
        return ttc_rule
    raise ValueError(f"unknown baseline {name!r}; expected one of {BASELINES}")
