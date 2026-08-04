from terachem_util.context import use, gpubox
import pytest


@pytest.fixture(scope="session", autouse=True)
def gpu_context():
    """Initializes GPU context for all tests in the session."""
    with use(gpubox([0])):
        yield
