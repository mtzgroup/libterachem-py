from .parser.function import Function, Arg
from .parser.klass import Class
from .util import make_fn_name, is_output_ref

from string import Template
from collections.abc import Generator

# fmt: off
TEMP_CPP = Template("""
// Generated code. DO NOT EDIT.

#include <nanobind/nanobind.h>
#include <$BOX/$HEADER>

#include "$BOX.hpp"
#include "util.hpp"

namespace nb = nanobind;
using namespace nb::literals;

void bind_$BOX(nb::module_& pm) {
    nb::module_ m = pm.def_submodule("$BOX");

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
    nb::class_<$NAME> $LOWERCASE_NAME(m, "$NAME");

    $METHODS
""")

TEMP_HPP = Template("""
#pragma once

// Generated code. DO NOT EDIT.

#include <nanobind/nanobind.h>

void bind_$BOX(nanobind::module_& pm);
"""[1:])
# fmt: on


def _args_transform(args: list[Arg]) -> Generator[tuple[str, str, str], None, None]:
    # yield arg for m.def signature, arg name for function call, arg literal for m.def annotation
    # For type conversion classes, see src/util.hpp
    for arg in args:
        arg_type = arg.arg_type
        call = arg.name
        lit = f'"{arg.name}"_a'
        if arg.default is not None:
            lit += f" = {arg.default}"
        match arg.arg_type.removeprefix("const "):
            case "double*" | "double**":
                arg_type, call = "pycarray_t<double>", f"arrd({arg.name})"
            case "int*":
                arg_type, call = "pycarray_t<int>", f"arri({arg.name})"
            case "char*":
                arg_type, call = "std::string", f"{arg.name}.c_str()"
            case "char* const*":
                arg_type, call = "std::vector<std::string>", f"list_str({arg.name})"
            case "DFIntegralMode":
                arg_type, call = "int", f"static_cast<DFIntegralMode>({arg.name})"
            case "PeriodicParameter":
                arg_type = "PeriodicBox::PeriodicParameter"
            case "ActiveSpaceInfo":
                arg_type = "CiBox::ActiveSpaceInfo"
            case "CIBoxOptions":
                arg_type = "CiBox::CiBoxOptions"
            case "THCFitBoxParams*":
                arg_type, call = "THCFitBox::THCFitBoxParams&", f"&{arg.name}"
        signature = f"{arg_type} {arg.name}"
        if arg.default is not None:
            signature += f" = {arg.default}"
        yield signature, call, lit


def _make_fn(fn: Function, prefix: str, decl: str = "m.def", nspace: str = "") -> str:
    if not fn.args:
        return TEMP_FUNCTION_NOARGS.substitute(
            DEF=decl,
            SNAKE_NAME=make_fn_name(fn, prefix),
            NSPACE=nspace,
            NAME=fn.name,
        )
    if any(is_output_ref(a.arg_type) for a in fn.args):
        refargs = [a for a in fn.args if is_output_ref(a.arg_type)]
        ordargs = [a for a in fn.args if not is_output_ref(a.arg_type)]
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
