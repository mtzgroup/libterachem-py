from string import Template

# fmt: off
TEMP_LIB = Template("""
// Generated code. DO NOT EDIT.

#include "jlcxx/jlcxx.hpp"

$INCLUDE_BOXES

$BIND_BOXES
"""[1:])

TEMP_BOX = Template("""
JLCXX_MODULE define_module_$NAME(jlcxx::Module &m) {
    define_$NAME(m);
}
"""[1:])

TEMP_CMAKE = Template("""
# Generated code. DO NOT EDIT.

add_library(terachem SHARED
    lib.cpp
    $BOXES_CPP
)
"""[1:])

TEMP_JL_MODULE = Template("""
# Generated code. DO NOT EDIT.

module LibTeraChem

$SUBMODULES

include("Util/Util.jl")

end
"""[1:])

TEMP_JL_SUBMODULE = Template("""
module $CAMEL_NAME
using CxxWrap
@wrapmodule(() -> joinpath(@__DIR__, "libterachem"), :define_module_$NAME)
function __init__()
    @initcxx
end
end
"""[1:])
# fmt: on


def gen_lib(boxes: list[str]) -> str:
    return TEMP_LIB.substitute(
        INCLUDE_BOXES="\n".join(f'#include "{box}.hpp"' for box in boxes),
        BIND_BOXES="\n".join(TEMP_BOX.substitute(NAME=box) for box in boxes),
    )


def gen_cmakelists(boxes: list[str]) -> str:
    return TEMP_CMAKE.substitute(
        BOXES_CPP="\n    ".join(f"{box}.cpp" for box in boxes),
    )


def gen_jl_module(boxes: list[str]) -> str:
    return TEMP_JL_MODULE.substitute(
        SUBMODULES="\n".join(
            TEMP_JL_SUBMODULE.substitute(NAME=box, CAMEL_NAME=_make_camel_name(box))
            for box in boxes
        ),
    )


def _make_camel_name(name: str) -> str:
    if name == "gpubox":
        return "GPUBox"
    return f"{name[:-3].capitalize()}Box"
