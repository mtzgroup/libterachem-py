import pytest
import subprocess
import sys
from pathlib import Path

EXAMPLE_DIR = Path(__file__).parent.parent / "example"
SKIP_EXAMPLES = ["terachem_util/pyscf/casscf_jk.py"]


def get_example_files():
    return [
        pytest.param(f, id=tid)
        for f in sorted(EXAMPLE_DIR.rglob("*.py"))
        if (tid := f.relative_to(EXAMPLE_DIR).as_posix()) not in SKIP_EXAMPLES
    ]


@pytest.fixture(scope="module", autouse=True)
def release_gpu_cache():
    # Free up GPU memory for child processes.
    if (cupy := sys.modules.get("cupy")) is not None:
        cupy.get_default_memory_pool().free_all_blocks()


@pytest.mark.parametrize("example_file", get_example_files())
def test_example(example_file):
    result = subprocess.run(
        [sys.executable, str(example_file)],
        cwd=example_file.parent,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if result.returncode == 0:
        return
    assert False, (
        f"Example file {example_file.name} failed to execute:\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )
