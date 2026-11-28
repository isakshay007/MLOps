import sys
from pathlib import Path

import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
# monitor.py imports air_quality as a top-level module, the way it runs inside the container
sys.path.insert(0, str(LAB_DIR / "ml"))
sys.path.insert(0, str(LAB_DIR / "kibana"))

import air_quality as aq  # noqa: E402


@pytest.fixture(scope="session")
def table():
    return aq.load_table()
