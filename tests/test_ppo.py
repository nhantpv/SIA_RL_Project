import numpy as np
import pytest
import torch

from src.agents.ppo import PPOAgent, compute_gae, ppo_loss

PARAMS = {"lr": 3e-4, "gamma": 0.9, "lam": 0.95, "clip": 0.2, "n_steps": 64, "n_epochs": 2,
          "minibatch_size": 16, "ent_coef": 0.01, "vf_coef": 0.5, "max_grad_norm": 0.5, "hidden": [32, 32]}
DIAG_KEYS = {"policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
             "explained_variance", "first_ratio_dev"}


def make(seed=0):
    return PPOAgent(obs_dim=4, n_actions=3, params=PARAMS, total_steps=1000, seed=seed)


def feed(agent, n, rng, done_every=10):
    out = []
    for i in range(1, n + 1):
        o, o2 = rng.normal(size=4).astype(np.float32), rng.normal(size=4).astype(np.float32)
        out.append(agent.observe(o, agent.act(o), 1.0, o2, i % done_every == 0, False))
    return out


def test_gae_bootstraps_at_time_limit_but_not_at_termination():
    t = lambda *x: torch.tensor(x)
    r, v, nv = t(1.0, 1.0, 1.0), t(0.5, 0.5, 0.5), t(0.5, 0.5, 2.0)
    adv, ret = compute_gae(r, v, nv, terminated=t(0.0, 0.0, 0.0), done=t(0.0, 0.0, 1.0), gamma=0.5, lam=0.5)
    assert adv.tolist() == pytest.approx([1.03125, 1.125, 1.5])
    assert ret.tolist() == pytest.approx([1.53125, 1.625, 2.0])
    adv, _ = compute_gae(r, v, nv, terminated=t(0.0, 0.0, 1.0), done=t(0.0, 0.0, 1.0), gamma=0.5, lam=0.5)
    assert adv.tolist() == pytest.approx([0.96875, 0.875, 0.5])
    adv, _ = compute_gae(r, v, nv, terminated=t(0.0, 1.0, 0.0), done=t(0.0, 1.0, 0.0), gamma=0.5, lam=0.5)
    assert adv.tolist() == pytest.approx([0.875, 0.5, 1.5])


def test_ppo_loss_hand_numbers():
    new, old = torch.log(torch.tensor([0.5, 0.9])), torch.log(torch.tensor([0.25, 0.9]))
    loss, info = ppo_loss(new, old, adv=torch.tensor([1.0, -1.0]), values=torch.tensor([1.0, 2.0]),
                          returns=torch.tensor([1.0, 2.0]), entropy=torch.zeros(2),
                          clip=0.2, vf_coef=0.5, ent_coef=0.01)
    assert loss.item() == pytest.approx(-0.1)
    assert info["clip_fraction"] == pytest.approx(0.5)
    loss, _ = ppo_loss(new, old, adv=torch.tensor([-1.0, -1.0]), values=torch.tensor([0.0, 0.0]),
                       returns=torch.tensor([2.0, 0.0]), entropy=torch.ones(2),
                       clip=0.2, vf_coef=0.5, ent_coef=0.01)
    assert loss.item() == pytest.approx(1.5 + 0.5 * 2.0 - 0.01)


def test_update_runs_every_n_steps_and_first_ratio_is_one():
    agent, rng = make(), np.random.default_rng(0)
    diags = feed(agent, 64, rng)
    assert all(d == {} for d in diags[:63])
    assert set(diags[63]) == DIAG_KEYS
    assert diags[63]["first_ratio_dev"] < 1e-5
    assert feed(agent, 63, rng)[-1] == {}


def test_observe_rejects_an_action_the_policy_did_not_sample():
    agent, obs = make(), np.zeros(4, np.float32)
    action = agent.act(obs)
    with pytest.raises(AssertionError):
        agent.observe(obs, (action + 1) % 3, 0.0, obs, False, False)


def test_act_samples_and_greedy_is_the_mode():
    agent, obs = make(), np.ones(4, np.float32)
    assert agent.greedy(obs) == int(agent.actor(torch.as_tensor(obs)[None]).argmax())
    assert len({agent.act(obs) for _ in range(200)}) > 1


def test_actor_and_critic_share_no_parameters():
    agent = make()
    assert not ({id(p) for p in agent.actor.parameters()} & {id(p) for p in agent.critic.parameters()})


def test_save_load_roundtrip(tmp_path):
    a, b = make(seed=0), make(seed=1)
    a.save(tmp_path / "m.pt")
    b.load(tmp_path / "m.pt")
    obs = np.random.default_rng(0).normal(size=(20, 4)).astype(np.float32)
    assert [a.greedy(o) for o in obs] == [b.greedy(o) for o in obs]


def test_same_seed_gives_the_same_agent():
    a, b = make(seed=3), make(seed=3)
    assert feed(a, 130, np.random.default_rng(0)) == feed(b, 130, np.random.default_rng(0))
