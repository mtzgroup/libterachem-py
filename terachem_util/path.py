from pathlib import Path
from os import environ
import subprocess
from importlib.machinery import PathFinder
from importlib import import_module
from functools import cache
import logging
import argparse
import sys

logger = logging.getLogger(__name__)


@cache
def get_terachem_path() -> Path:
    runtime = _runtime_path()
    tc_env = environ.get("TeraChem")
    if runtime is not None:
        if tc_env and tc_env != str(runtime):
            logger.warning(
                f"Using the libterachem-py-rt runtime at {runtime}, "
                f"despite environment variable $TeraChem is set to {tc_env}"
            )
        return runtime
    if tc_env:
        return Path(tc_env)
    raise RuntimeError(
        "No TeraChem path found. "
        "Install the libterachem-py-rt runtime package or set environment variable $TeraChem."
    )


def _runtime_path() -> Path | None:
    try:
        import libterachem_rt
    except ModuleNotFoundError:
        return None
    return libterachem_rt.path


def doctor(show_ldd: bool = False) -> int:
    logger.info("Running runtime import probe...")
    result = subprocess.run(
        [sys.executable, "-m", "terachem_util.path", "--probe"],
        env={**environ, "LD_BIND_NOW": "1"},
        check=False,
    )
    if show_ldd:
        logger.info(
            "\nStandalone ldd (without libterachem-py-rt runtime preloads; "
            "'not found' may coexist with a successful import):"
        )
        subprocess.run(["ldd", str(_core_lib())], check=False)
    return result.returncode


def _core_lib() -> Path:
    package = PathFinder.find_spec("terachem_box")
    assert package is not None, "Python package terachem_box not found"
    spec = PathFinder.find_spec(
        "terachem_box._core", package.submodule_search_locations
    )
    assert spec is not None and spec.origin is not None, "terachem_box._core not found"
    return Path(spec.origin)


def _probe():
    logger.info(f"TeraChem data: {get_terachem_path()}")
    core = import_module("terachem_box._core")
    logger.info(f"Import succeeded: {core.__file__}")
    logger.info("All loaded files in Python process:")
    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/"):
            paths.add(fields[5])
    for path in sorted(paths):
        print(f"  {path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(
        description="Check the actual TeraChem runtime import."
    )
    parser.add_argument(
        "--ldd", action="store_true", help="also show standalone ELF dependencies"
    )
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.probe:
        _probe()
    else:
        sys.exit(doctor(args.ldd))
