import sys

import gymnasium as gym
import highway_env
import torch


def test_python_and_library_versions():
    assert sys.version_info[:2] == (3, 13)
    assert highway_env.__version__ == "1.12.2"
    assert gym.__version__ == "1.4.0"
    assert torch.__version__.split("+")[0] == "2.15.0"
    assert not torch.cuda.is_available()


def test_highway_v0_default_spaces():
    env = gym.make("highway-v0")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (5, 5)
    assert env.action_space.n == 5
    assert env.unwrapped.config["policy_frequency"] == 1
    assert env.unwrapped.config["simulation_frequency"] == 15
    assert env.unwrapped.config["duration"] == 40
    env.close()
