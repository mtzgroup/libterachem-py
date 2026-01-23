from attrs import define, Factory

import re
from timeit import default_timer as timer
from contextlib import contextmanager
from typing import Any, Callable, Iterator


RE_FMT_WIDTH = re.compile(r"^\{:(\d+)")


@define
class Field:
    header: str
    format: str

    @property
    def width(self) -> int:
        match = RE_FMT_WIDTH.match(self.format)
        if match is None:
            return 0
        return int(match.group(1))


@define
class Tabulator:
    order: list[str] = Factory(list)
    fields: dict[str, Field] = Factory(dict)
    values: dict[str, Any] = Factory(dict)

    def add_field(self, *, after: str | None = None, **fields: tuple[str, str]) -> None:
        idx = self.order.index(after) if after is not None else len(self.order)
        self.order[idx + 1 : idx + 1] = fields.keys()
        for name, (header, format) in fields.items():
            self.fields[name] = Field(header, format)

    def add_value(self, **values: Any) -> None:
        self.values |= values

    def sprint_header(self) -> str:
        return "  ".join(
            f"{self.fields[name].header:>{self.fields[name].width}}"
            for name in self.order
        )

    def sprint(self) -> str:
        return "  ".join(
            self.fields[name].format.format(self.values[name]) for name in self.order
        )


@contextmanager
def timeblock(callback: Callable[[float], None]) -> Iterator[None]:
    start = timer()
    try:
        yield
    finally:
        end = timer()
        callback(end - start)
