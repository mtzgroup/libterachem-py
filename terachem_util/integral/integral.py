from .periodicbox import use_periodicbox
from .intbox import use_intbox
from .intbox_ecp import use_intbox_ecp
from .dftbox import use_dft
from .protocol import Integrals, IntOptions, IntegralFactory, IntegralContext
from ..context import ensure_gpubox
from ..system import System, PeriodicSystem
from ..basis import BasisInfo

from contextlib import contextmanager, ExitStack
from collections.abc import Iterator


@contextmanager
def use_integral(
    system: System,
    basis: str,
    dft: bool = False,
    opts: IntOptions | None = None,
) -> Iterator[Integrals]:
    opts = opts or IntOptions()
    bi = BasisInfo.from_basis_file(basis, system.atm_names)
    intw = Integrals(opts, system, bi)
    ensure_gpubox()
    with ExitStack() as stack:
        if isinstance(system, PeriodicSystem):
            intw = stack.enter_context(use_periodicbox(intw))
        else:
            intw = stack.enter_context(use_intbox(intw))
            if bi.has_ecp:
                intw = stack.enter_context(use_intbox_ecp(intw))
        if dft:
            intw = stack.enter_context(use_dft(intw))
        yield intw


def chained(factory: IntegralFactory, *wrappers: IntegralContext) -> IntegralFactory:
    @contextmanager
    def composed(system, basis, dft=False, opts=None):
        with ExitStack() as stack:
            intw = stack.enter_context(factory(system, basis, dft, opts))
            for w in wrappers:
                intw = stack.enter_context(w(intw))
            yield intw

    return composed
