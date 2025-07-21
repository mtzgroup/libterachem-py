from clang.cindex import Token
from attrs import Factory, define

from .function import Function, parse_function
from .util import SupportsNext, m, n, Peekable, clean_docs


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
    tokens = Peekable(tokens)
    while (t := n(tokens)) is not None:
        if m(t, "PUNCTUATION", "}"):
            assert m(n(tokens), "PUNCTUATION", ";")
            break
        if m(t, "KEYWORD", "public"):
            current_public = True
            assert m(n(tokens), "PUNCTUATION", ":")
            t = n(tokens)
        elif m(t, "KEYWORD", "private"):
            current_public = False
            assert m(n(tokens), "PUNCTUATION", ":")
            t = n(tokens)
        if not current_public:
            continue

        tokens._next = t
        current_docs = []
        while m(tokens.peek(), "COMMENT"):
            current_docs.append(next(tokens).spelling)
        is_static = False
        if m(tokens.peek(), "KEYWORD", "static"):
            next(tokens)
            is_static = True
        fn = parse_function(tokens)
        mt = Method(
            return_type=fn.return_type,
            name=fn.name,
            args=fn.args,
            docs=clean_docs(current_docs),
            is_static=is_static,
        )
        k.methods.append(mt)

    return k
