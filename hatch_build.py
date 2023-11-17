from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from packaging import version

import subprocess
from pathlib import Path


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        libs = list(map(str, Path(".").glob("terachem.*.so")))
        assert len(libs) == 1, "Found multiple terachem.*.so files"
        lib = libs[0]
        build_data["force_include"] |= {lib: lib}
        build_data["pure_python"] = False
        py_ver = lib.split(".")[1].split("-")[1]
        glibc_ver = get_glibc_spec(lib).replace(".", "_")
        build_data["tag"] = f"cp{py_ver}-cp{py_ver}-manylinux_{glibc_ver}_x86_64"


def get_glibc_spec(lib):
    libstrs = subprocess.run(
        ["strings", lib], capture_output=True, encoding="utf-8"
    ).stdout
    glibc_vers = [
        version.parse(ls.removeprefix("GLIBC_"))
        for ls in libstrs.splitlines()
        if ls.startswith("GLIBC_")
    ]
    return str(max(glibc_vers))
