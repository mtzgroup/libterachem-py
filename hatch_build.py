from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from hatchling.metadata.plugin.interface import MetadataHookInterface
from packaging import version

import subprocess
from pathlib import Path
from functools import cache
import re


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        lib = find_lib()
        lib_norm = re.sub(r"\.cu\d+", "", lib)
        build_data["force_include"] |= {lib: lib_norm}
        build_data["pure_python"] = False
        py_ver = lib.split(".")[2].split("-")[1]
        glibc_ver = get_glibc_spec(lib).replace(".", "_")
        build_data["tag"] = f"cp{py_ver}-cp{py_ver}-manylinux_{glibc_ver}_x86_64"


class CustomMetadataHook(MetadataHookInterface):
    def update(self, metadata):
        lib = find_lib()
        cuda_major = lib.split(".")[1][2:]
        base_version = self.config.get("base_version")
        metadata["version"] = f"{base_version}+cuda{cuda_major}"


@cache
def find_lib():
    libs = list(map(str, Path(".").glob("terachem.*.so")))
    assert len(libs) == 1, f"Found multiple terachem.*.so files: {libs}"
    return libs[0]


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
