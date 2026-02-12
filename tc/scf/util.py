from terachem_util.integral import IntWrapper
from .protocol import SCFMethod, is_dft

from attrs import define, Factory

import re
from timeit import default_timer as timer
from contextlib import contextmanager
from functools import wraps
from enum import IntFlag, auto
from typing import Any, Callable, Iterator, ContextManager, cast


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

    def add_timing(self, field_key: str) -> ContextManager[None]:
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


def time_integral(intw: IntWrapper, tab: Tabulator, method: SCFMethod) -> IntWrapper:
    def _wrap_method[M: Callable](fn: M, field_key: str, field_name: str) -> M:
        if field_key not in tab.fields:
            tab.add_field(after="t", **{field_key: (field_name, "{:5.2f}")})

        def _timer_callback(t: float) -> None:
            if field_key in tab.values:  # multiple calls in one cycle
                tab.values[field_key] += t
            else:
                tab.add_value(**{field_key: t})

        @wraps(fn)
        def wrapped(*args, **kwargs):
            with timeblock(_timer_callback):
                return fn(*args, **kwargs)

        return cast(M, wrapped)

    r = _relavent_methods(method)
    if r & IntegralMethod.XC_FOCK:
        intw.xc_fock = _wrap_method(intw.xc_fock, "t_xc", "XC")
        intw.uxc_fock = _wrap_method(intw.uxc_fock, "t_xc", "XC")
    if r & IntegralMethod.K_FOCK:
        intw.k_fock = _wrap_method(intw.k_fock, "t_k", "K")
    if r & IntegralMethod.J_FOCK:
        intw.j_fock = _wrap_method(intw.j_fock, "t_j", "J")
    return intw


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
