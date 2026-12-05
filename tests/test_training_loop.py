import numpy as np
import pytest

from src.envs import make_env as me
from src.envs.make_env import EnvSpec, make_env
from src.envs.record import IDLE, LANE_LEFT
from src.train import make_agent, training_loop

EMPTY = {"vehicles_count": 0, "initial_lane_id": 1}


class Spy:
    def __init__(self, action):
        self.action, self.calls = action, []

    def act(self, obs):
        return self.action

    def observe(self, obs, action, reward, next_obs, terminated, truncated):
        self.calls.append((action, reward, terminated, truncated))
        return {}


def test_agent_gets_the_action_it_proposed_and_the_reward_of_the_executed_one(tiny_cfg, monkeypatch):
    monkeypatch.setattr(me, "apply_shield", lambda road, ego, action, cfg: (IDLE, "lane_change_blocked"))
    spy, ref = Spy(LANE_LEFT), Spy(IDLE)
    training_loop(spy, make_env(EnvSpec("medium", "default", True, penalty=0.1), tiny_cfg, overrides=EMPTY), 4, seed=0)
    training_loop(ref, make_env(EnvSpec("medium", "default", False), tiny_cfg, overrides=EMPTY), 4, seed=0)
    assert [c[0] for c in spy.calls] == [LANE_LEFT] * 4
    assert [c[1] for c in spy.calls] == pytest.approx([c[1] - 0.1 for c in ref.calls])


def test_callbacks_and_reset_at_the_time_limit(tiny_cfg):
    env = make_env(EnvSpec("medium", "default", False), tiny_cfg, overrides=EMPTY)
    spy, episodes, steps = Spy(IDLE), [], []
    training_loop(spy, env, 15, seed=0, on_step=lambda s, d: steps.append(s), on_episode=episodes.append)
    assert steps == list(range(1, 16))
    assert [(e["episode"], e["step"], e["length"]) for e in episodes] == [(0, 6, 6), (1, 12, 6)]
    assert len(episodes[0]["records"]) == 6
    assert episodes[0]["ret"] == pytest.approx(sum(c[1] for c in spy.calls[:6]))
    assert [c[3] for c in spy.calls[:6]] == [False] * 5 + [True]
    assert not any(c[2] for c in spy.calls)


def test_make_agent(tiny_cfg):
    assert type(make_agent("ddqn", 25, 5, tiny_cfg.algo_params("ddqn", "default"), 100, 0)).__name__ == "DDQNAgent"
    assert type(make_agent("ppo", 25, 5, tiny_cfg.algo_params("ppo", "default"), 100, 0)).__name__ == "PPOAgent"
    with pytest.raises(ValueError):
        make_agent("sac", 25, 5, {}, 100, 0)


@pytest.mark.parametrize("algo", ["ddqn", "ppo"])
def test_both_agents_train_on_highway(tiny_cfg, algo):
    env = make_env(EnvSpec("medium", "C", True), tiny_cfg)
    agent = make_agent(algo, env.observation_space.shape[0], env.action_space.n,
                       tiny_cfg.algo_params(algo, "default"), 150, 0)
    diags = []
    training_loop(agent, env, 150, seed=0, on_step=lambda s, d: diags.append(d))
    assert any(diags)
    assert all(np.isfinite(list(d.values())).all() for d in diags if d)
