import numpy as np
import pytest
import torch

from src.agents.ddqn import DDQNAgent, ReplayBuffer, ddqn_target, epsilon_at

PARAMS = {"lr": 5e-4, "gamma": 0.9, "eps_start": 1.0, "eps_end": 0.05, "eps_fraction": 0.3,
          "buffer_size": 1000, "batch_size": 16, "learning_starts": 32, "target_update": 20,
          "hidden": [32, 32], "max_grad_norm": 10.0}


def make(seed=0, total=1000):
    return DDQNAgent(obs_dim=4, n_actions=3, params=PARAMS, total_steps=total, seed=seed)


def feed(agent, n, rng, terminated=False, truncated=False):
    out = []
    for _ in range(n):
        o, o2 = rng.normal(size=4).astype(np.float32), rng.normal(size=4).astype(np.float32)
        out.append(agent.observe(o, agent.act(o), 1.0, o2, terminated, truncated))
    return out


def test_target_selects_with_online_net_and_evaluates_with_target_net():
    y = ddqn_target(torch.tensor([[1.0, 5.0], [3.0, 2.0]]), torch.tensor([[10.0, 20.0], [30.0, 40.0]]),
                    reward=torch.tensor([1.0, 1.0]), terminated=torch.tensor([0.0, 1.0]), gamma=0.9)
    assert y.tolist() == pytest.approx([19.0, 1.0])
    y = ddqn_target(torch.tensor([[5.0, 1.0]]), torch.tensor([[10.0, 20.0]]),
                    torch.tensor([0.0]), torch.tensor([0.0]), 0.9)
    assert y.tolist() == pytest.approx([9.0])        # plain DQN would give 18.0


def test_epsilon_schedule():
    assert epsilon_at(0, 1000, PARAMS) == 1.0
    assert epsilon_at(150, 1000, PARAMS) == pytest.approx(0.525)
    assert epsilon_at(300, 1000, PARAMS) == pytest.approx(0.05)
    assert epsilon_at(999, 1000, PARAMS) == pytest.approx(0.05)


def test_replay_buffer_overwrites_oldest_and_samples_tensors():
    buf = ReplayBuffer(capacity=3, obs_dim=2, seed=0)
    for i in range(5):
        buf.add(np.full(2, i, np.float32), i % 2, float(i), np.full(2, i + 1, np.float32), i == 4)
    assert len(buf) == 3
    batch = buf.sample(64)
    assert set(batch) == {"obs", "action", "reward", "next_obs", "terminated"}
    assert batch["obs"].shape == (64, 2) and batch["action"].dtype == torch.int64
    assert set(batch["reward"].tolist()) <= {2.0, 3.0, 4.0}


def test_time_limit_truncation_is_not_stored_as_terminal():
    agent, rng = make(), np.random.default_rng(0)
    feed(agent, 1, rng, terminated=False, truncated=True)
    feed(agent, 1, rng, terminated=True, truncated=False)
    assert agent.buffer.terminated[:2].tolist() == [0.0, 1.0]


def test_learning_starts_then_returns_diagnostics():
    agent, rng = make(), np.random.default_rng(0)
    diags = feed(agent, 40, rng)
    assert all(d == {} for d in diags[:31])
    assert set(diags[31]) == {"loss", "q_mean", "epsilon"}


def test_target_network_is_hard_synced_every_target_update_steps():
    agent, rng = make(), np.random.default_rng(0)

    def same():
        return all(torch.equal(a, b) for a, b in zip(agent.q_net.parameters(), agent.target_net.parameters()))

    assert same()
    feed(agent, 39, rng)
    assert not same()
    feed(agent, 1, rng)
    assert same()


def test_greedy_is_argmax_and_exploration_decays():
    agent = make(total=100)
    obs = np.ones(4, np.float32)
    assert agent.greedy(obs) == int(agent.q_net(torch.as_tensor(obs)[None]).argmax())
    assert len({agent.act(obs) for _ in range(200)}) > 1
    agent.steps = 100
    assert [agent.act(obs) for _ in range(200)].count(agent.greedy(obs)) > 150


def test_save_load_roundtrip(tmp_path):
    a, b = make(seed=0), make(seed=1)
    a.save(tmp_path / "m.pt")
    b.load(tmp_path / "m.pt")
    obs = np.random.default_rng(0).normal(size=(20, 4)).astype(np.float32)
    assert [a.greedy(o) for o in obs] == [b.greedy(o) for o in obs]


def test_same_seed_gives_the_same_agent():
    a, b = make(seed=3), make(seed=3)
    assert feed(a, 60, np.random.default_rng(0)) == feed(b, 60, np.random.default_rng(0))


def test_eps_decay_steps_replaces_the_fraction_of_the_run():
    p = {**PARAMS, "eps_decay_steps": 30}
    for total in (100, 1000, 200_000):
        assert epsilon_at(0, total, p) == 1.0
        assert epsilon_at(15, total, p) == pytest.approx(0.525)
        assert epsilon_at(30, total, p) == pytest.approx(0.05)
    # 30 000 steps and 0.3 x 100 000 give the same schedule, number for number
    q = {**PARAMS, "eps_decay_steps": 30_000}
    assert all(epsilon_at(s, 100_000, q) == epsilon_at(s, 100_000, PARAMS) for s in range(0, 40_000, 7))


def test_one_update_per_step_is_the_default_and_more_updates_take_more_gradient_steps():
    def run(params):
        agent = DDQNAgent(obs_dim=4, n_actions=3, params=params, total_steps=1000, seed=0)
        return agent, feed(agent, 60, np.random.default_rng(0))

    def adam_steps(agent):
        return int(next(iter(agent.optimizer.state.values()))["step"])

    base, base_diags = run(PARAMS)
    one, one_diags = run({**PARAMS, "updates_per_step": 1})
    assert one_diags == base_diags
    assert all(torch.equal(a, b) for a, b in zip(base.q_net.parameters(), one.q_net.parameters()))
    four, four_diags = run({**PARAMS, "updates_per_step": 4})
    assert adam_steps(base) == 60 - 32 + 1 and adam_steps(four) == 4 * (60 - 32 + 1)
    assert set(four_diags[-1]) == {"loss", "q_mean", "epsilon"}
