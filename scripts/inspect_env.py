"""Record the environment configuration and check what each meta-action does."""
import argparse
import json
import platform
from pathlib import Path
from typing import Sequence

import gymnasium
import highway_env
import numpy as np
import torch

from src.config import ProjectConfig, load_config
from src.envs.make_env import EnvSpec, make_env
from src.envs.record import ACTION_NAMES, FASTER, IDLE, LANE_LEFT, LANE_RIGHT, SLOWER

SCENARIOS = {
    "IDLE": (1, [IDLE] * 3),
    "FASTER": (1, [FASTER] * 3),
    "SLOWER": (1, [SLOWER] * 3),
    "LANE_LEFT": (1, [LANE_LEFT] * 3),
    "LANE_RIGHT": (1, [LANE_RIGHT] * 3),
    "FASTER_x2": (1, [FASTER] * 2),
    "SLOWER_x2": (1, [SLOWER] * 2),
    "FASTER_then_SLOWER": (1, [FASTER] * 3 + [SLOWER]),
    "LANE_LEFT_at_left_edge": (0, [LANE_LEFT] * 3),
    "LANE_RIGHT_at_right_edge": (3, [LANE_RIGHT] * 3),
}


def _versions() -> dict[str, str]:
    return {"python": platform.python_version(), "highway_env": highway_env.__version__,
            "gymnasium": gymnasium.__version__, "torch": torch.__version__, "numpy": np.__version__}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def env_snapshot(cfg: ProjectConfig) -> dict:
    env = make_env(EnvSpec("medium", "default", False), cfg)
    env.reset(seed=0)
    base = env.unwrapped
    snapshot = {
        "config": _jsonable(dict(base.config)),
        "observation_shape": list(base.observation_space.shape),
        "observation_see_behind": bool(base.observation_type.see_behind),
        "actions": {str(i): name for i, name in enumerate(ACTION_NAMES)},
        "target_speeds": [float(v) for v in base.vehicle.target_speeds],
        "versions": _versions(),
    }
    env.close()
    return snapshot


def action_semantics(cfg: ProjectConfig) -> dict[str, list[dict]]:
    out = {}
    for name, (lane, actions) in SCENARIOS.items():
        env = make_env(EnvSpec("medium", "default", False), cfg,
                       overrides={"vehicles_count": 0, "initial_lane_id": lane})
        env.reset(seed=0)
        steps = []
        for i, action in enumerate(actions, 1):
            env.step(action)
            ego = env.unwrapped.vehicle
            steps.append({"step": i, "lane": int(ego.lane_index[2]), "target_lane": int(ego.target_lane_index[2]),
                          "speed": float(ego.speed), "target_speed": float(ego.target_speed)})
        env.close()
        out[name] = steps
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--out", default="results")
    args = parser.parse_args(argv)
    cfg = load_config(args.config_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "env_config.json").write_text(json.dumps(env_snapshot(cfg), indent=2), encoding="utf-8")
    (out / "action_semantics.json").write_text(json.dumps(action_semantics(cfg), indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
