import gymnasium as gym
import numpy as np
import pytest

from src.train import make_agent, training_loop

CARTPOLE = {
    "ddqn": {"lr": 5e-4, "gamma": 0.99, "eps_start": 1.0, "eps_end": 0.05, "eps_fraction": 0.2,
             "buffer_size": 50_000, "batch_size": 64, "learning_starts": 1_000, "target_update": 500,
             "hidden": [128, 128], "max_grad_norm": 10.0},
    "ppo": {"lr": 3e-4, "gamma": 0.99, "lam": 0.95, "clip": 0.2, "n_steps": 512, "n_epochs": 10,
            "minibatch_size": 64, "ent_coef": 0.01, "vf_coef": 0.5, "max_grad_norm": 0.5, "hidden": [64, 64]},
}
TOTAL_STEPS, CHECK_EVERY, EPISODES, TARGET = 100_000, 5_000, 20, 475.0


class Solved(Exception):
    pass


def greedy_return(agent):
    env, total = gym.make("CartPole-v1"), 0.0
    for i in range(EPISODES):
        obs, _ = env.reset(seed=10_000 + i)
        done = False
        while not done:
            obs, reward, terminated, truncated, _ = env.step(agent.greedy(np.asarray(obs, np.float32)))
            total += reward
            done = terminated or truncated
    return total / EPISODES


def solves(algo, seed):
    agent = make_agent(algo, 4, 2, CARTPOLE[algo], TOTAL_STEPS, seed)

    def check(step, diag):
        if step % CHECK_EVERY == 0 and greedy_return(agent) >= TARGET:
            raise Solved

    try:
        training_loop(agent, gym.make("CartPole-v1"), TOTAL_STEPS, seed, on_step=check)
    except Solved:
        return True
    return False


@pytest.mark.slow
@pytest.mark.parametrize("algo", ["ddqn", "ppo"])
def test_cartpole_gate(algo):
    assert sum(solves(algo, seed) for seed in (0, 1, 2)) >= 2
