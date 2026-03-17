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
        if lib is None:
            return
        build_data["pure_python"] = False
        py_ver = lib.name.split(".")[1].split("-")[1]
        glibc_ver = get_glibc_spec(lib).replace(".", "_")
        build_data["tag"] = f"cp{py_ver}-cp{py_ver}-manylinux_{glibc_ver}_x86_64"


class CustomMetadataHook(MetadataHookInterface):
    def update(self, metadata):
        base_version = self.config.get("base_version")
        cuda_major = find_cuda_major()
        if cuda_major is None:
            metadata["version"] = base_version
            return
        metadata["version"] = f"{base_version}+cuda{cuda_major}"


@cache
def find_lib():
    libs = list(Path("terachem").glob("__init__.*.so"))
    if len(libs) == 0:
        print("No terachem extension found, assuming in-place build")
        return None
    assert len(libs) == 1, f"Found multiple terachem extensions: {libs}"
    return libs[0]


@cache
def find_cuda_major():
    proc = subprocess.run(["nvcc", "--version"], capture_output=True, text=True)
    if proc.returncode != 0:
        return None
    match = re.search(r"release (\d+)\.\d+", proc.stdout)
    if match is None:
        return None
    return match.group(1)


def get_glibc_spec(lib):
    libstrs = subprocess.run(
        ["strings", str(lib)], capture_output=True, encoding="utf-8"
    ).stdout
    glibc_vers = [
        version.parse(ls.removeprefix("GLIBC_"))
        for ls in libstrs.splitlines()
        if ls.startswith("GLIBC_")
    ]
    return str(max(glibc_vers))
