import pytest
import subprocess
import sys
from pathlib import Path

SKIP_EXAMPLES = {"pyscf_casscf_jk.py"}


def get_example_files():
    example_dir = Path(__file__).parent.parent / "example"
    return [
        pytest.param(f, id=f.name)
        for f in example_dir.glob("*.py")
        if f.name not in SKIP_EXAMPLES
    ]


@pytest.mark.parametrize("example_file", get_example_files())
def test_example(example_file):
    result = subprocess.run(
        [sys.executable, str(example_file)],
        cwd=example_file.parent,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode == 0:
        return
    assert False, (
        f"Example file {example_file.name} failed to execute:\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )
