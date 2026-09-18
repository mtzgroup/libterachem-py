from .parser.function import Function, Arg
from .parser.klass import Class
from .util import make_fn_name, TYPE_CPP2PY, TYPE_EXTRA, is_output_ref

from string import Template

# fmt: off
TEMP_PYI = Template("""
# Generated code. DO NOT EDIT.

import numpy as np
from numpy.typing import NDArray
$EXTRA_IMPORTS
# fmt: off
$FUNCTIONS
$CLASSES
# fmt: on
"""[1:])

TEMP_FUNCTION = Template("""
def $SNAKE_NAME($ARGS) -> $RETURN_TYPE:
    r\"\"\"$DOCS\"\"\"
""")

TEMP_CLASS = Template("""
class $NAME:
    r\"\"\"$DOCS\"\"\"
    $METHODS
""")
# fmt: on


def _type_conv(t: str) -> str:
    return TYPE_CPP2PY[t.removeprefix("const ")]


def _make_arg(a: Arg) -> str:
    r = f"{a.name}: {_type_conv(a.arg_type)}"
    if a.default is not None:
        default = {"true": "True", "false": "False"}.get(a.default, a.default)
        r += f" = {default}"
    return r


def _make_doc(docs: list[str], args: list[Arg]) -> str:
    ds = "\n\n    ".join("\n    ".join(d.split("\n")) for d in docs)
    if any(a.docs for a in args):
        ds += "\n\n    Args:\n"
        ds += "\n".join(
            f"        {a.name}: " + "\n            ".join(a.docs)
            for a in args
            if a.docs
        )
    if "\n" in ds:
        return ds + "\n    "
    return ds


def _make_fn(fn: Function, prefix: str) -> str:
    args, return_type = fn.args, _type_conv(fn.return_type)
    if any(is_output_ref(a.arg_type) for a in args):
        args = [a for a in args if not is_output_ref(a.arg_type)]
        refargs = [a for a in fn.args if is_output_ref(a.arg_type)]
        return_type = (
            _type_conv(refargs[0].arg_type)
            if len(refargs) == 1
            else f"tuple[{', '.join(_type_conv(a.arg_type) for a in refargs)}]"
        )
    return TEMP_FUNCTION.substitute(
        SNAKE_NAME=make_fn_name(fn, prefix),
        RETURN_TYPE=return_type,
        ARGS=", ".join(_make_arg(a) for a in args),
        DOCS=_make_doc(fn.docs, fn.args),
    )


def gen_pyi(prefix: str, functions: list[Function], classes: list[Class]) -> str:
    imp = f"\n{TYPE_EXTRA[prefix]}\n" if prefix in TYPE_EXTRA else ""
    fns = "".join(_make_fn(fn, prefix) for fn in functions)
    kls = "".join(
        TEMP_CLASS.substitute(
            NAME=kl.name,
            DOCS=_make_doc(kl.docs, []),
            METHODS="\n    ".join(
                ("@staticmethod\n    " if mt.is_static else "\n    ")
                + _make_fn(mt, prefix).removeprefix("\n").replace("\n", "\n    ")
                for mt in kl.methods
            ),
        )
        for kl in classes
    )
    return TEMP_PYI.substitute(EXTRA_IMPORTS=imp, FUNCTIONS=fns, CLASSES=kls)
