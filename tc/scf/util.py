from terachem_util.integral import IntWrapper
from .protocol import SCFMethod, is_dft

from attrs import define, Factory

import re
from timeit import default_timer as timer
from contextlib import contextmanager, AbstractContextManager
from enum import IntFlag, auto
from collections.abc import Callable, Iterator
from typing import Any, cast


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

    def add_timing(self, field_key: str) -> AbstractContextManager[None]:
        return timeblock(lambda t: self.add_value(**{field_key: t}))

    def sprint_header(self) -> str:
        return "  ".join(
            f"{self.fields[name].header:>{self.fields[name].width}}"
            for name in self.order
        )

    def sprint(self) -> str:
        s = "  ".join(
            self.fields[name].format.format(self.values[name])
            if name in self.values
            else f"{'n/a':>{self.fields[name].width}}"
            for name in self.order
        )
        self.values.clear()
        return s


@contextmanager
def timeblock(callback: Callable[[float], Any]) -> Iterator[None]:
    start = timer()
    try:
        yield
    finally:
        end = timer()
        callback(end - start)


@define
class TimedIntegralWrapper:
    intw: IntWrapper
    tab: Tabulator
    method: SCFMethod

    def __attrs_post_init__(self):
        r = _relavent_methods(self.method)
        for m, field_key, field_name in [
            (IntegralMethod.XC_FOCK, "t_xc", "XC"),
            (IntegralMethod.K_FOCK, "t_k", "K"),
            (IntegralMethod.J_FOCK, "t_j", "J"),
        ]:
            if m & r:
                self.tab.add_field(after="t", **{field_key: (field_name, "{:5.2f}")})

    def j_fock(self, *args, **kwargs):
        return self._wrap(lambda: self.intw.j_fock(*args, **kwargs), "t_j")

    def k_fock(self, *args, **kwargs):
        return self._wrap(lambda: self.intw.k_fock(*args, **kwargs), "t_k")

    @property
    def k_fock_mo(self):
        inner = self.intw.k_fock_mo
        if inner is None:
            return None
        return lambda *a, **k: self._wrap(lambda: inner(*a, **k), "t_k")

    def xc_fock(self, *args, **kwargs):
        return self._wrap(lambda: self.intw.xc_fock(*args, **kwargs), "t_xc")

    def uxc_fock(self, *args, **kwargs):
        return self._wrap(lambda: self.intw.uxc_fock(*args, **kwargs), "t_xc")

    def _wrap(self, fn: Callable, field_key: str):
        def _timer_callback(t: float):
            if field_key in self.tab.values:  # multiple calls in one cycle
                self.tab.values[field_key] += t
            else:
                self.tab.add_value(**{field_key: t})

        with timeblock(_timer_callback):
            return fn()

    def __getattr__(self, name: str):
        return getattr(self.intw, name)

    def cast(self) -> IntWrapper:
        return cast(IntWrapper, self)


class IntegralMethod(IntFlag):
    J_FOCK = auto()
    K_FOCK = auto()
    XC_FOCK = auto()


def _relavent_methods(m: SCFMethod) -> IntegralMethod:
    r = IntegralMethod.J_FOCK
    if is_dft(m):
        r |= IntegralMethod.XC_FOCK
        if m.k_params:
            r |= IntegralMethod.K_FOCK
    else:
        r |= IntegralMethod.K_FOCK
    return r
