from string import Template

# fmt: off
TEMP_LIB = Template("""
// Generated code. DO NOT EDIT.

#include <pybind11/pybind11.h>

$INCLUDE_BOXES

$INCLUDE_TYPES

namespace py = pybind11;

PYBIND11_MODULE(terachem, m) {
    m.doc() = "TeraChem pybind11 interface";

    $BIND_BOXES

    py::module m_types = m.def_submodule("types");
    $BIND_TYPES
}
"""[1:])
# fmt: on


def gen_lib(boxes: list[str], types: list[str]) -> str:
    return TEMP_LIB.substitute(
        INCLUDE_BOXES="\n".join(f'#include "{box}.hpp"' for box in boxes),
        INCLUDE_TYPES="\n".join(f'#include "types/{typ}.hpp"' for typ in types),
        BIND_BOXES="\n    ".join(f"bind_{box}(m);" for box in boxes),
        BIND_TYPES="\n    ".join(f"bind_{typ}_types(m_types);" for typ in types),
    )
