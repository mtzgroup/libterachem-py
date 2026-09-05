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
        lib = find_lib()
        if lib is None:
            metadata["version"] = base_version
            return
        cuda_major = find_cuda_major(lib)
        metadata["version"] = f"{base_version}+cuda{cuda_major}"


@cache
def find_lib():
    libs = list(Path("terachem").glob("__init__.*.so"))
    if len(libs) == 0:
        print("No terachem extension found, assuming in-place build")
        return None
    assert len(libs) == 1, f"Found multiple terachem extensions: {libs}"
    return libs[0]


def find_cuda_major(lib):
    match = re.search(r"\blibcudart\.so\.(\d+)\b", ldd(lib))
    assert match is not None, f"No CUDA runtime dependency found in {lib}"
    return match.group(1)


def get_glibc_spec(lib):
    glibc_vers = re.findall(r"\bGLIBC_(\d+(?:\.\d+)+)\b", inspect_elf(lib))
    return str(max(version.parse(v) for v in glibc_vers))


@cache
def ldd(lib):
    return subprocess.run(
        ["ldd", str(lib)], capture_output=True, text=True, check=False
    ).stdout


@cache
def inspect_elf(lib):
    return subprocess.run(
        ["readelf", "--dynamic", "--version-info", str(lib)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
