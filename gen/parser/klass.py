from clang.cindex import Token
from attrs import Factory, define

from .function import Function, parse_function
from .util import SupportsNext, m, n, Peekable, clean_docs, skip_declaration


@define
class Method(Function):
    is_static: bool = False

    def __repr__(self) -> str:
        return ("static " if self.is_static else "") + super().__repr__()


@define
class Class:
    name: str
    methods: list[Method]
    docs: list[str] = Factory(list)
    namespaces: list[str] = Factory(list)

    def __repr__(self) -> str:
        name = "::".join([*self.namespaces, self.name])
        return f"class {name}:\n    " + "\n    ".join(
            repr(method) for method in self.methods
        )


def parse_class(tokens: SupportsNext[Token]) -> Class:
    t = n(tokens)
    assert m(t, "IDENTIFIER")
    k = Class(name=t.spelling, methods=[])
    assert m(n(tokens), "PUNCTUATION", "{")

    current_public = False
    current_docs = []
    tokens = Peekable(tokens)
    while (t := n(tokens)) is not None:
        if m(t, "PUNCTUATION", "}"):
            assert m(n(tokens), "PUNCTUATION", ";")
            break
        if m(t, "KEYWORD", "public") or m(t, "KEYWORD", "private"):
            current_public = t.spelling == "public"
            assert m(n(tokens), "PUNCTUATION", ":")
            current_docs = []
            continue
        if m(t, "COMMENT"):
            current_docs.append(t.spelling)
            continue
        docs, current_docs = current_docs, []
        if m(t, "KEYWORD", "class") or m(t, "KEYWORD", "struct"):  # nested type
            skip_declaration(tokens)
            continue
        if not current_public:
            continue

        is_static = m(t, "KEYWORD", "static")
        if not is_static:
            tokens._next = t
        fn = parse_function(tokens)
        mt = Method(
            return_type=fn.return_type,
            name=fn.name,
            args=fn.args,
            docs=clean_docs(docs),
            is_static=is_static,
        )
        k.methods.append(mt)

    return k
