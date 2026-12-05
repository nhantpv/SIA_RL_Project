"""Training loop shared by both agents."""
from typing import Callable, Mapping

from src.agents.ddqn import DDQNAgent
from src.agents.ppo import PPOAgent


def make_agent(algo: str, obs_dim: int, n_actions: int, params: Mapping, total_steps: int, seed: int):
    if algo == "ddqn":
        return DDQNAgent(obs_dim, n_actions, params, total_steps, seed)
    if algo == "ppo":
        return PPOAgent(obs_dim, n_actions, params, total_steps, seed)
    raise ValueError(f"unknown algorithm {algo!r}; expected 'ddqn' or 'ppo'")


def training_loop(agent, env, total_steps: int, seed: int, on_step: Callable[[int, dict], None] | None = None,
                  on_episode: Callable[[dict], None] | None = None) -> None:
    """Run `total_steps` environment steps. The env is seeded only at the first reset.

    The agent always observes the action it proposed; reward and next state come from the executed action
    (the shield, if any, is part of the environment).
    """
    obs, _ = env.reset(seed=seed)
    episode, ret, length, records = 0, 0.0, 0, []
    for step in range(1, total_steps + 1):
        action = agent.act(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        diag = agent.observe(obs, action, reward, next_obs, terminated, truncated)
        ret, length = ret + float(reward), length + 1
        if "record" in info:
            records.append(info["record"])
        if on_step is not None:
            on_step(step, diag)
        if terminated or truncated:
            if on_episode is not None:
                on_episode({"episode": episode, "step": step, "ret": ret, "length": length, "records": records})
            episode, ret, length, records = episode + 1, 0.0, 0, []
            obs, _ = env.reset()
        else:
            obs = next_obs
