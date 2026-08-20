from .protocol import MOPartition
from terachem_util.typing import NDArrayf64

import numpy as np
from attrs import define, frozen

from typing import Iterator, Self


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


def build_kappa_from_step(step: OrbitalStepBlocks, mo: MOPartition) -> NDArrayf64:
    closed, active, virtual = mo.space
    kappa = np.zeros((mo.nmo, mo.nmo), dtype=np.float64)
    kappa[closed, virtual] = step.ia
    kappa[active, virtual] = step.ta
    kappa[closed, active] = step.it
    kappa = np.triu(kappa, k=1)
    return kappa - kappa.T


def build_step_from_antisymmetric_matrix(
    kappa: NDArrayf64, mo: MOPartition
) -> OrbitalStepBlocks:
    layout = OrbitalStepLayout.from_mo(mo)
    step = OrbitalStepBlocks.allocate(layout)
    closed, active, virtual = mo.space
    step.it[...] = kappa[closed, active]
    step.ia[...] = kappa[closed, virtual]
    step.ta[...] = kappa[active, virtual]
    return step


def pack_antisymmetric_matrix(kappa: NDArrayf64, mo: MOPartition) -> NDArrayf64:
    return build_step_from_antisymmetric_matrix(kappa, mo).x


def build_mixed_trial_matrices(
    x: NDArrayf64, mo: MOPartition
) -> tuple[NDArrayf64, NDArrayf64]:
    step = OrbitalStepBlocks(x, OrbitalStepLayout.from_mo(mo))
    d1 = np.zeros((mo.nmo, mo.nmo), dtype=np.float64)
    d2 = np.zeros((mo.n_active, mo.nmo), dtype=np.float64)
    closed, active, virtual = mo.space
    d1[closed, active] = step.it
    d2[:, closed] = -step.it.T
    d1[closed, virtual] = step.ia
    d2[:, virtual] = step.ta
    return d1, d2


def build_orbital_response_opdm(
    orbital_response: OrbitalStepBlocks,
    target_active_opdm: NDArrayf64,
    mo: MOPartition,
    include_closed_terms: bool = True,
) -> NDArrayf64:
    z_pq = build_kappa_from_step(orbital_response, mo)
    dt = np.zeros((mo.nmo, mo.nmo), dtype=np.float64)
    n_closed = mo.n_closed
    n_active = mo.n_active

    temp = target_active_opdm @ z_pq[n_closed : n_closed + n_active, :]
    for t, tabs in enumerate(range(n_closed, n_closed + n_active)):
        dt[tabs, :] = temp[t, :]
        dt[:, tabs] = temp[t, :]
    if include_closed_terms:
        for i in range(n_closed):
            for tabs in range(n_closed, n_closed + n_active):
                val = 2.0 * z_pq[i, tabs]
                dt[i, tabs] += val
                dt[tabs, i] += val
        for i in range(n_closed):
            for aabs in range(n_closed + n_active, mo.nmo):
                dt[i, aabs] = 2.0 * z_pq[i, aabs]
                dt[aabs, i] = 2.0 * z_pq[i, aabs]
    return dt
