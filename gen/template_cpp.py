from typing import Generator

from .parser.function import Function, Arg
from .parser.klass import Class
from .util import make_fn_name

from string import Template

# fmt: off
TEMP_CPP = Template("""
// Generated code. DO NOT EDIT.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <$BOX/$HEADER>

#include "$BOX.hpp"
#include "util.hpp"

namespace py = pybind11;
using namespace py::literals;

void bind_$BOX(py::module& pm) {
    py::module m = pm.def_submodule("$BOX");

    $FUNCTIONS
    $CLASSES
}
"""[1:])

TEMP_FUNCTION = Template("""
    $DEF("$SNAKE_NAME", []($ARGS) {
        return $NSPACE$NAME($ARGS_NAMES);
    }, "", $ARGS_LITERALS);
""".strip())
TEMP_FUNCTION_NOARGS = Template("""
    $DEF("$SNAKE_NAME", &$NSPACE$NAME);
""".strip())
TEMP_FUNCTION_REFARGS = Template("""
    $DEF("$SNAKE_NAME", []($ARGS) {
        $REFDEFS
        $NSPACE$NAME($ARGS_NAMES);
        return $REFRETURNS;
    }, "", $ARGS_LITERALS);
""".strip())

TEMP_CLASS = Template("""
    py::class_<$NAME> $LOWERCASE_NAME(m, "$NAME");

    $METHODS
""")

TEMP_HPP = Template("""
#pragma once

// Generated code. DO NOT EDIT.

#include <pybind11/pybind11.h>

void bind_$BOX(pybind11::module& pm);
"""[1:])
# fmt: on


def _args_transform(args: list[Arg]) -> Generator[tuple[str, str, str], None, None]:
    # yield arg for m.def signature, arg name for function call, arg literal for m.def annotation
    # For type conversion classes, see src/util.hpp
    for arg in args:
        lit = f'"{arg.name}"_a'
        match arg.arg_type.removeprefix("const "):
            case "double*" | "double**":
                yield f"pycarray_t<double> {arg.name}", f"arrd({arg.name})", lit
            case "int*":
                yield f"pycarray_t<int> {arg.name}", f"arri({arg.name})", lit
            case "char* const*":
                yield (
                    f"std::vector<std::string> {arg.name}",
                    f"list_str({arg.name})",
                    lit,
                )
            case "PeriodicParameter":
                yield f"PeriodicBox::PeriodicParameter {arg.name}", arg.name, lit
            case "ActiveSpaceInfo":
                yield f"CiBox::ActiveSpaceInfo {arg.name}", arg.name, lit
            case "CIBoxOptions":
                yield f"CiBox::CiBoxOptions {arg.name}", arg.name, lit
            case _:
                yield f"{arg.arg_type} {arg.name}", arg.name, lit


def _make_fn(fn: Function, prefix: str, decl: str = "m.def", nspace: str = "") -> str:
    if not fn.args:
        return TEMP_FUNCTION_NOARGS.substitute(
            DEF=decl,
            SNAKE_NAME=make_fn_name(fn, prefix),
            NSPACE=nspace,
            NAME=fn.name,
        )
    if any(a.arg_type.endswith("&") for a in fn.args):
        refargs = [a for a in fn.args if a.arg_type.endswith("&")]
        ordargs = [a for a in fn.args if not a.arg_type.endswith("&")]
        args, ordargs_names, args_literals = list(zip(*_args_transform(ordargs)))
        argname2ordarg = {arg.name: oan for arg, oan in zip(ordargs, ordargs_names)}
        return TEMP_FUNCTION_REFARGS.substitute(
            DEF=decl,
            SNAKE_NAME=make_fn_name(fn, prefix),
            NSPACE=nspace,
            NAME=fn.name,
            ARGS=", ".join(args),
            ARGS_NAMES=", ".join(argname2ordarg.get(a.name, a.name) for a in fn.args),
            ARGS_LITERALS=", ".join(args_literals),
            REFDEFS=" ".join(
                f"{a.arg_type.removesuffix('&')} {a.name};" for a in refargs
            ),
            REFRETURNS=(
                refargs[0].name
                if len(refargs) == 1
                else f"std::make_tuple({', '.join(a.name for a in refargs)})"
            ),
        )
    return TEMP_FUNCTION.substitute(
        DEF=decl,
        SNAKE_NAME=make_fn_name(fn, prefix),
        NSPACE=nspace,
        NAME=fn.name,
        ARGS=", ".join((args := list(zip(*_args_transform(fn.args))))[0]),
        ARGS_NAMES=", ".join(args[1]),
        ARGS_LITERALS=", ".join(args[2]),
    )


def _make_nspace(namespaces: list[str]) -> str:
    if not namespaces:
        return ""
    return "::".join(namespaces) + "::"


def gen_cpp(
    box: str, prefix: str, header: str, functions: list[Function], classes: list[Class]
) -> str:
    fns = "\n\n    ".join(
        _make_fn(fn, prefix, nspace=_make_nspace(fn.namespaces)) for fn in functions
    )
    kls = "\n\n    ".join(
        TEMP_CLASS.substitute(
            NAME=kl.name,
            LOWERCASE_NAME=kl.name.lower(),
            METHODS="\n\n    ".join(
                _make_fn(
                    mt,
                    prefix,
                    decl=f"{kl.name.lower()}.{'def_static' if mt.is_static else 'def'}",
                    nspace=_make_nspace([*kl.namespaces, kl.name]),
                )
                for mt in kl.methods
            ),
        )
        for kl in classes
    )
    return TEMP_CPP.substitute(BOX=box, HEADER=header, FUNCTIONS=fns, CLASSES=kls)


def gen_hpp(box: str) -> str:
    return TEMP_HPP.substitute(BOX=box)
