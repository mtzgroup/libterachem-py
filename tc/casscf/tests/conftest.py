from terachem_util import use, gpubox
from terachem_util.system import System
import pytest


@pytest.fixture(scope="session", autouse=True)
def gpu_context():
    with use(gpubox([0])):
        yield


@pytest.fixture
def h2() -> System:
    return System.from_str("H 0.0 0.0 0.0\nH 0.0 0.0 0.74").with_(spinmult=1)
