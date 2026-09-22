from .periodicbox import use_periodicbox
from .intbox import use_intbox
from .intbox_ecp import use_intbox_ecp
from .dftbox import use_dft
from .protocol import (
    Integrals,
    IntOptions,
    IntegralFactory,
    IntegralContext,
    IntWrapper,
)
from ..context import ensure_gpubox
from ..system import System, PeriodicSystem
from ..basis import BasisInfo, MAX_ANGMOM_AUX
from ..typing import NDArrayf64

from contextlib import contextmanager, ExitStack
from collections.abc import Iterator


@contextmanager
def use_integral(
    system: System,
    basis: str,
    dft: bool = False,
    opts: IntOptions | None = None,
    *,
    aux_basis: str | None = None,
) -> Iterator[Integrals]:
    opts = opts or IntOptions()
    bi = BasisInfo.from_basis_file(basis, system.atm_names)
    aux_bi = None
    if aux_basis is not None:
        aux_bi = BasisInfo.from_basis_file(aux_basis, system.atm_names, MAX_ANGMOM_AUX)
    intw = Integrals(opts, system, bi, aux_bi)
    ensure_gpubox()
    with ExitStack() as stack:
        if isinstance(system, PeriodicSystem):
            assert aux_bi is None, "aux basis is not supported for periodic systems"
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


def k_fock_maybe_mo(
    intw: IntWrapper,
    den: NDArrayf64,
    orbitals: NDArrayf64 | None,
    fock: NDArrayf64,
    fr: float,
    lr: float = 0.0,
    omega: float = 0.0,
) -> None:
    if orbitals is not None and intw.k_fock_mo is not None:
        intw.k_fock_mo(orbitals, orbitals, fock, fr, lr, omega)
    else:
        intw.k_fock(den, fock, fr, lr, omega)


def k_grad_maybe_mo(
    intw: IntWrapper,
    den: NDArrayf64,
    orbitals: NDArrayf64 | None,
    grad: NDArrayf64,
    fr: float,
    lr: float = 0.0,
    omega: float = 0.0,
) -> None:
    if orbitals is not None and intw.k_grad_mo is not None:
        intw.k_grad_mo(orbitals, orbitals, grad, fr, lr, omega)
    else:
        intw.k_grad(den, den, grad, True, fr, lr, omega)
