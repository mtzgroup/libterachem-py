from .periodicbox import use_periodicbox
from .intbox import use_intbox
from .intbox_ecp import use_intbox_ecp
from .protocol import (
    Integrals,
    IntOptions,
    IntegralBase,
    IntegralLayer,
    IntWrapper,
)
from ..context import ensure_gpubox
from ..system import System, PeriodicSystem
from ..basis import BasisInfo, BasisSpec, BasisSpecLike, MAX_ANGMOM_AUX
from ..linalg import factor_symmetric
from ..typing import NDArrayf64

from contextlib import contextmanager, ExitStack
from collections.abc import Iterator


@contextmanager
def use_integral(
    system: System,
    basis: BasisSpecLike,
    opts: IntOptions | None = None,
) -> Iterator[Integrals]:
    opts = opts or IntOptions()
    basis = BasisSpec.of(basis)
    bi = BasisInfo.from_basis_file(basis.name, system.atm_names)
    aux_bi = None
    if basis.aux is not None:
        aux_bi = BasisInfo.from_basis_file(basis.aux, system.atm_names, MAX_ANGMOM_AUX)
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
        yield intw


def chained(base: IntegralBase, *layers: IntegralLayer) -> IntegralBase:
    @contextmanager
    def composed(system, basis, opts=None):
        with base(system, basis, opts) as intw, stack_layers(intw, *layers) as intw:
            yield intw

    return composed


@contextmanager
def stack_layers(intw: Integrals, *layers: IntegralLayer) -> Iterator[Integrals]:
    with ExitStack() as stack:
        for layer in layers:
            intw = stack.enter_context(layer(intw))
        yield intw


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


def k_fock_mo_density(
    intw: IntWrapper,
    den_mo: NDArrayf64,
    mo_coeff: NDArrayf64,
    fock: NDArrayf64,
    fr: float,
    lr: float = 0.0,
    omega: float = 0.0,
) -> None:
    if intw.k_fock_mo is not None:
        intw.k_fock_mo(*_ao_factors(den_mo, mo_coeff), fock, fr, lr, omega)
    else:
        intw.k_fock(mo_coeff @ den_mo @ mo_coeff.T, fock, fr, lr, omega)


def k_grad_mo_density(
    intw: IntWrapper,
    den_mo: NDArrayf64,
    mo_coeff: NDArrayf64,
    grad: NDArrayf64,
    fr: float,
    lr: float = 0.0,
    omega: float = 0.0,
) -> None:
    if intw.k_grad_mo is not None:
        intw.k_grad_mo(*_ao_factors(den_mo, mo_coeff), grad, fr, lr, omega)
    else:
        den = mo_coeff @ den_mo @ mo_coeff.T
        intw.k_grad(den, den, grad, True, fr, lr, omega)


def _ao_factors(
    den_mo: NDArrayf64, mo_coeff: NDArrayf64
) -> tuple[NDArrayf64, NDArrayf64]:
    left, right = factor_symmetric(den_mo)
    c_left = mo_coeff @ left
    return c_left, c_left if right is left else mo_coeff @ right
