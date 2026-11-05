from clang.cindex import Token

from typing import Protocol, TypeGuard


class SupportsNext[T](Protocol):
    def __next__(self) -> T: ...


COMMENT_PREFIX = [
    "//! ",
    "//!< ",
    "/// ",
    "/*! ",
    " *  ",
    "   *  ",
    "/**",
    " * ",
    " */",
    " **/",
    "// ",
    " *",
    "   *",
    "//////////////////////////////////////////////////////////////////////////////",  # lol, CIBox
]
COMMENT_SUFFIX = [
    " */",
]


def n(tokens: SupportsNext[Token]) -> Token | None:
    t = next(tokens, None)
    # if t is not None:
    #     print(f"next: {t.kind.name} {t.spelling}")
    return t


def m(t: Token | None, name: str, spelling: str | None = None) -> TypeGuard[Token]:
    if t is None:
        return False
    # print(f"matching {t.kind.name} {t.spelling} to {name} {spelling}")
    if t.kind.name != name:
        return False
    if spelling is not None and t.spelling != spelling:
        return False
    return True


def skip_block(tokens: SupportsNext[Token]) -> None:
    """Consume tokens through the `}` matching an already consumed `{`."""
    depth = 1
    while depth and (t := n(tokens)) is not None:
        if m(t, "PUNCTUATION", "{"):
            depth += 1
        elif m(t, "PUNCTUATION", "}"):
            depth -= 1


def skip_declaration(tokens: SupportsNext[Token]) -> None:
    """Consume tokens through the declaration's `;`, skipping any `{...}` body."""
    while (t := n(tokens)) is not None and not m(t, "PUNCTUATION", ";"):
        if m(t, "PUNCTUATION", "{"):
            skip_block(tokens)


def clean_docs(docs: list[str]) -> list[str]:
    def clean_line(line: str) -> str:
        for x in COMMENT_PREFIX:
            if line.startswith(x):
                line = line.removeprefix(x)
                break
        for x in COMMENT_SUFFIX:
            line = line.removesuffix(x)
        return line

    return ["\n".join(clean_line(line) for line in p.splitlines()) for p in docs]


class Peekable[T]:
    def __init__(self, it: SupportsNext[T]) -> None:
        self.it = it
        self._next: T | None = None

    def __next__(self) -> T:
        if self._next is None:
            return next(self.it)
        else:
            ret, self._next = self._next, None
            return ret

    def peek(self) -> T:
        if self._next is None:
            self._next = next(self.it)
        return self._next
