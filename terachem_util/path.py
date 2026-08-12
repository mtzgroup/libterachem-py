from pathlib import Path
from os import environ
import subprocess
from importlib.util import find_spec
from functools import cache
import logging

logger = logging.getLogger(__name__)


@cache
def get_terachem_path() -> Path:
    bundled = _get_terachem_mod().parent / "TeraChem"
    tc_env = environ.get("TeraChem")
    if bundled.exists():
        if tc_env and tc_env != str(bundled):
            logger.warning(
                f"Using bundled TeraChem runtime at {bundled}, "
                f"despite environment variable $TeraChem is set to {tc_env}"
            )
        return bundled
    if tc_env:
        return Path(tc_env)
    raise RuntimeError(
        "No TeraChem path found."
        "Install the TeraChem runtime package or set environment variable $TeraChem."
    )


def _get_terachem_mod() -> Path:
    mod = find_spec("terachem")
    if mod is None or mod.origin is None:
        raise RuntimeError("Python extension module terachem not found")
    return Path(mod.origin)


def doctor():
    terachem_mod = _get_terachem_mod()
    _run(["ldd", str(terachem_mod)])
    _run(["ls", str(get_terachem_path())])


def _run(cmd: list[str]):
    logger.info(f"> {' '.join(cmd)}")
    return subprocess.run(cmd, check=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    doctor()
