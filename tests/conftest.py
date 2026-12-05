from pathlib import Path

import pytest

from src.config import load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config(Path("tests/fixtures/configs_spec"))


@pytest.fixture(scope="session")
def live_cfg():
    return load_config(Path("configs"))


@pytest.fixture(scope="session")
def tiny_cfg():
    return load_config(Path("tests/fixtures/configs"))
