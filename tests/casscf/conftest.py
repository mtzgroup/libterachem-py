from terachem_util.system import System
import pytest

from ._test_utils import H2


@pytest.fixture
def h2() -> System:
    return H2
