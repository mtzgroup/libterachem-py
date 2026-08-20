from terachem_util.context import use, gpubox
from terachem_util.system import System
import pytest

from ._test_utils import H2


@pytest.fixture(scope="session", autouse=True)
def gpu_context():
    with use(gpubox([0])):
        yield


@pytest.fixture
def h2() -> System:
    return H2
