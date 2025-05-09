# Currently, the parser is implemented with the token-level API of libclang.
# This is probably unnecessarily low-level, and it might be better to use the
# cursor-level API instead in the future.
import clang.cindex
from clang.cindex import Token

from .function import Function, parse_function
from .klass import Class, parse_class
from .util import SupportsNext, m, n, clean_docs

from pathlib import Path
from typing import Generator

__all__ = ["extract_all_signatures"]


def parse(tokens: SupportsNext[Token]) -> Generator[Function | Class, None, None]:
    previous_comment = []
    t = n(tokens)
    while t is not None:
        match t.kind.name:
            case "COMMENT":
                previous_comment = []
                while m(t, "COMMENT"):
                    previous_comment.append(t.spelling)
                    t = n(tokens)
            case "IDENTIFIER" if t.spelling == "DSOGLOBAL":
                # wild DSOGLOBAL! Assume it's a function
                func = parse_function(tokens)
                func.docs = clean_docs(previous_comment)
                previous_comment = []
                yield func
                t = n(tokens)
            case "KEYWORD" if t.spelling == "class":
                export = True
                if not m((t := n(tokens)), "IDENTIFIER", "DSOGLOBAL"):
                    export = False
                k = parse_class(tokens)
                if not export:
                    continue
                k.docs = clean_docs(previous_comment)
                previous_comment = []
                yield k
                t = n(tokens)
            case "KEYWORD" if t.spelling == "namespace":
                # skip namespace
                while not m((t := n(tokens)), "PUNCTUATION", "}"):
                    pass
            case "IDENTIFIER" if t.spelling in ["define", "undef"]:
                t = n(tokens)  # skip define/undef DSOGLOBAL
                t = n(tokens)
            case _:
                t = n(tokens)


def extract_all_signatures(fname: str) -> tuple[list[Function], list[Class]]:
    s = Path(fname).read_text()
    idx = clang.cindex.Index.create()
    tu = idx.parse(
        "tmp.cpp", args=["-std=c++17"], unsaved_files=[("tmp.cpp", s)], options=0
    )
    # for t in tu.get_tokens(extent=tu.cursor.extent):
    #    print(t.kind, t.spelling)
    # return []

    fnk = list(parse(tu.get_tokens(extent=tu.cursor.extent)))
    return (
        [fn for fn in fnk if isinstance(fn, Function)],
        [k for k in fnk if isinstance(k, Class)],
    )
