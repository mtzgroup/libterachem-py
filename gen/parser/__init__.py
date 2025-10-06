# Currently, the parser is implemented with the token-level API of libclang.
# The cursor-level API does not actually yield a straight-forward AST,
# so we're using the token-level API for now.
import clang.cindex
from clang.cindex import Token

from .function import Function, parse_function
from .klass import Class, parse_class
from .util import SupportsNext, m, n, clean_docs

from pathlib import Path
from typing import Generator

__all__ = ["extract_all_signatures"]

NAMESPACE_BLACKLIST = {
    "ThreadPool",  # Currently the `run`'s signature breaks the parser
}


def parse(tokens: SupportsNext[Token]) -> Generator[Function | Class, None, None]:
    previous_comment = []
    namespace_stack = []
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
                func.namespaces = namespace_stack.copy()
                func.docs = clean_docs(previous_comment)
                previous_comment = []
                yield func
                t = n(tokens)
            case "KEYWORD" if t.spelling == "class":
                export = True
                if not m((t := n(tokens)), "IDENTIFIER", "DSOGLOBAL"):
                    export = False
                k = parse_class(tokens)
                k.namespaces = namespace_stack.copy()
                if not export:
                    continue
                k.docs = clean_docs(previous_comment)
                previous_comment = []
                yield k
                t = n(tokens)
            case "KEYWORD" if t.spelling == "namespace":
                t = n(tokens)
                assert t
                ns = t.spelling
                if ns in NAMESPACE_BLACKLIST:
                    t = skip_block(tokens)
                    continue
                namespace_stack.append(ns)
                assert m((t := n(tokens)), "PUNCTUATION", "{")
                t = n(tokens)
            case "KEYWORD" if t.spelling == "struct":
                t = n(tokens)
                t = n(tokens)
                if t and t.spelling == "{":
                    t = skip_block(tokens)
                continue
            case "PUNCTUATION" if t.spelling == "}":
                if namespace_stack:
                    namespace_stack.pop()
                t = n(tokens)
            case "IDENTIFIER" if t.spelling in ["define", "undef"]:
                t = n(tokens)  # skip define/undef DSOGLOBAL
                t = n(tokens)
            case _:
                t = n(tokens)


def skip_block(tokens: SupportsNext[Token]) -> Token | None:
    while (t := n(tokens)) is not None:
        if m(t, "PUNCTUATION", "}"):
            break
    return n(tokens)


def extract_all_signatures(fname: Path | str) -> tuple[list[Function], list[Class]]:
    s = Path(fname).read_text()
    idx = clang.cindex.Index.create()
    tu = idx.parse(
        "tmp.cpp", args=["-std=c++17"], unsaved_files=[("tmp.cpp", s)], options=0
    )
    # for t in tu.get_tokens(extent=tu.cursor.extent):
    #    print(t.kind, t.spelling)
    # return []

    assert tu.cursor
    fnk = list(parse(tu.get_tokens(extent=tu.cursor.extent)))
    return (
        [fn for fn in fnk if isinstance(fn, Function)],
        [k for k in fnk if isinstance(k, Class)],
    )
