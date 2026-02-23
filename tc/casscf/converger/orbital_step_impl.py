from .tensor_ops import signed_floor
from ..protocol import MOPartition
from terachem_util.typing import NDArrayf64

import numpy as np
from scipy.linalg import expm
from attrs import frozen, define

from typing import cast, Self, Iterator


@frozen
class OrbitalStepLayout(MOPartition):
    @classmethod
    def from_mo(cls, mo: MOPartition) -> Self:
        return cls(n_closed=mo.n_closed, n_active=mo.n_active, nmo=mo.nmo)

    @property
    def n_it(self) -> int:
        return self.n_closed * self.n_active

    @property
    def n_ia(self) -> int:
        return self.n_closed * self.n_virtual

    @property
    def n_ta(self) -> int:
        return self.n_active * self.n_virtual

    @property
    def size(self) -> int:
        return self.n_it + self.n_ia + self.n_ta


@define
class OrbitalStepBlocks:
    # flattened vector of step blocks, in TeraChem convention order: it, ia, ta
    x: NDArrayf64
    layout: OrbitalStepLayout

    def __attrs_post_init__(self) -> None:
        assert self.x.shape == (self.layout.size,), (
            "orbital step vector has wrong shape"
        )

    @classmethod
    def allocate(cls, layout: OrbitalStepLayout) -> Self:
        return cls(x=np.zeros((layout.size,), dtype=np.float64), layout=layout)

    @property
    def it(self) -> NDArrayf64:
        m = self.x[: self.layout.n_it]
        return m.reshape((self.layout.n_closed, self.layout.n_active))

    @property
    def ia(self) -> NDArrayf64:
        m = self.x[self.layout.n_it : self.layout.n_it + self.layout.n_ia]
        return m.reshape((self.layout.n_closed, self.layout.n_virtual))

    @property
    def ta(self) -> NDArrayf64:
        m = self.x[self.layout.n_it + self.layout.n_ia :]
        return m.reshape((self.layout.n_active, self.layout.n_virtual))

    def __iter__(self) -> Iterator[NDArrayf64]:
        yield from (self.it, self.ia, self.ta)


def apply_orbital_step(
    mo_coeff: NDArrayf64,
    g_blocks: OrbitalStepBlocks,
    hdiag_blocks: OrbitalStepBlocks,
    mo: MOPartition,
    hessian_floor: float,
) -> tuple[NDArrayf64, NDArrayf64]:
    step = build_diagonal_orbital_step(g_blocks, hdiag_blocks, hessian_floor)
    return apply_orbital_step_blocks(mo_coeff, step, mo)


def build_diagonal_orbital_step(
    g_blocks: OrbitalStepBlocks,
    hdiag_blocks: OrbitalStepBlocks,
    hessian_floor: float | None = None,
) -> OrbitalStepBlocks:
    g, h = g_blocks.x, hdiag_blocks.x
    if hessian_floor is not None:
        h = signed_floor(h, hessian_floor)
    return OrbitalStepBlocks(-g / h, g_blocks.layout)


def apply_orbital_step_blocks(
    mo_coeff: NDArrayf64, step: OrbitalStepBlocks, mo: MOPartition
) -> tuple[NDArrayf64, NDArrayf64]:
    kappa = build_kappa_from_step(step, mo)
    u = expm(kappa)
    mo_new = mo_coeff @ u.T
    return mo_new, cast(NDArrayf64, u)


def build_kappa_from_step(step: OrbitalStepBlocks, mo: MOPartition) -> NDArrayf64:
    clsd, acti, virt = mo.space
    kappa = np.zeros((mo.nmo, mo.nmo), dtype=np.float64)
    kappa[clsd, virt] = step.ia
    kappa[acti, virt] = step.ta
    kappa[clsd, acti] = step.it

    kappa = np.triu(kappa, k=1)
    return kappa - kappa.T
