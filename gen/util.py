import re

RE_LEADING_CAP = re.compile(r"(.)([A-Z][a-z]+)")
RE_MULTIPLE_CAPS = re.compile(r"([a-z0-9])([A-Z])")
RE_1E = re.compile(r"^1e")

TYPE_CPP2PY = {
    "void": "None",
    "float": "float",
    "double": "float",
    "double&": "float",
    "double*": "NDArray[np.float64]",
    "double**": "NDArray[np.float64]",
    "int": "int",
    "DFIntegralMode": "int",
    "size_t": "int",
    "int*": "NDArray[np.int32]",
    "bool": "bool",
    "char*": "str",
    "char* const*": "list[str]",
    "PeriodicParameter": "PeriodicParameter",
    "CiBox::ActiveSpaceInfo": "ActiveSpaceInfo",
    "CiBox::CiBoxOptions": "CIBoxOptions",
    "CiBox::CiSolveRequest&": "CiSolveRequest",
    "THCFitBox::THCFitBoxParams*": "THCFitBoxParams",
}

TYPE_EXTRA = {
    "PeriodicBox": "from .types.periodicbox import PeriodicParameter",
    "CIBox": "from .types.cibox import ActiveSpaceInfo, CIBoxOptions, CiSolveRequest",
    # "THCFitBox": "from .types.thcfitbox import THCFitBoxParams, THCFitBoxMethod, THCFitBoxGridPruneMode",
    "THCFitBox": "from .types.thcfitbox import THCFitBoxParams",
}


def is_output_ref(arg_type: str) -> bool:
    return arg_type.endswith("&") and not arg_type.startswith("const ")


def camel_to_snake(name):
    name = RE_LEADING_CAP.sub(r"\1_\2", name)
    return RE_MULTIPLE_CAPS.sub(r"\1_\2", name).lower().replace("__", "_")


def make_fn_name(fn, prefix):
    return RE_1E.sub("one_e", camel_to_snake(fn.name.removeprefix(prefix)))
