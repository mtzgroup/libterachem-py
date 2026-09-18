from .parser.function import Function, Arg
from .parser.klass import Class
from .util import make_fn_name

from string import Template
from collections.abc import Generator

# fmt: off
TEMP_CPP = Template("""
// Generated code. DO NOT EDIT.

#include <$BOX/$BOX.h>

#include "$BOX.hpp"
#include "util.hpp"

void define_$BOX(jlcxx::Module& m) {
    $FUNCTIONS
    $CLASSES
}
"""[1:])

TEMP_FUNCTION = Template("""
    $DEF("$SNAKE_NAME", []($ARGS) {
        return $NSPACE$NAME($ARGS_NAMES);
    });
""".strip())
TEMP_FUNCTION_NOARGS = Template("""
    $DEF("$SNAKE_NAME", &$NSPACE$NAME);
""".strip())
TEMP_FUNCTION_REFARGS = Template("""
    $DEF("$SNAKE_NAME", []($ARGS) {
        $REFDEFS
        $NSPACE$NAME($ARGS_NAMES);
        return $REFRETURNS;
    });
""".strip())

TEMP_CLASS = Template("""
    $METHODS
""")

TEMP_HPP = Template("""
#pragma once

// Generated code. DO NOT EDIT.

#include <jlcxx/jlcxx.hpp>

void define_$BOX(jlcxx::Module& m);
"""[1:])
# fmt: on


def _args_transform(args: list[Arg]) -> Generator[tuple[str, str], None, None]:
    # yield arg for m.method signature, arg name for function call
    # For type conversion classes, see cpp/util.hpp
    for arg in args:
        match arg.arg_type.removeprefix("const "):
            case "char* const*":
                yield (
                    f"jlcxx::ArrayRef<const char*> {arg.name}",
                    f"list_str({arg.name})",
                )
            case "DFIntegralMode":
                yield f"int {arg.name}", f"static_cast<DFIntegralMode>({arg.name})"
            case "PeriodicParameter":
                yield f"PeriodicBox::PeriodicParameter {arg.name}", arg.name
            case _:
                yield f"{arg.arg_type} {arg.name}", arg.name


def _make_fn(
    fn: Function, prefix: str, decl: str = "m.method", nspace: str = ""
) -> str:
    mutating = any(
        not a.arg_type.startswith("const ") and a.arg_type.endswith("*")
        for a in fn.args
    )
    snake_name = make_fn_name(fn, prefix) + ("!" if mutating else "")
    # FIXME: remove hardcoded check
    if not any(
        "char*" in a.arg_type
        or a.arg_type.endswith("&")
        or a.arg_type.removeprefix("const ") == "DFIntegralMode"
        for a in fn.args
    ):
        return TEMP_FUNCTION_NOARGS.substitute(
            DEF=decl,
            SNAKE_NAME=snake_name,
            NSPACE=nspace,
            NAME=fn.name,
        )
    if any(a.arg_type.endswith("&") for a in fn.args):
        refargs = [a for a in fn.args if a.arg_type.endswith("&")]
        ordargs = [a for a in fn.args if not a.arg_type.endswith("&")]
        args, ordargs_names = list(zip(*_args_transform(ordargs)))
        argname2ordarg = {arg.name: oan for arg, oan in zip(ordargs, ordargs_names)}
        return TEMP_FUNCTION_REFARGS.substitute(
            DEF=decl,
            SNAKE_NAME=snake_name,
            NSPACE=nspace,
            NAME=fn.name,
            ARGS=", ".join(args),
            ARGS_NAMES=", ".join(argname2ordarg.get(a.name, a.name) for a in fn.args),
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
        SNAKE_NAME=snake_name,
        NSPACE=nspace,
        NAME=fn.name,
        ARGS=", ".join((args := list(zip(*_args_transform(fn.args))))[0]),
        ARGS_NAMES=", ".join(args[1]),
    )


def _make_nspace(namespaces: list[str]) -> str:
    if not namespaces:
        return ""
    return "::".join(namespaces) + "::"


def gen_cpp(
    box: str, prefix: str, functions: list[Function], classes: list[Class]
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
                    decl="m.method",
                    nspace=_make_nspace([*kl.namespaces, kl.name]),
                )
                for mt in kl.methods
            ),
        )
        for kl in classes
    )
    return TEMP_CPP.substitute(BOX=box, FUNCTIONS=fns, CLASSES=kls)


def gen_hpp(box: str) -> str:
    return TEMP_HPP.substitute(BOX=box)
