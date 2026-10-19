from .protocol import (
    _Unsupported,
    Integrals,
    IntegralLayer,
    JKTerms,
)
from ..linalg import asarray, asnumpy
from ..typing import NDArrayf64

from attrs import define, evolve

from contextlib import contextmanager
from collections.abc import Iterator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..thc import GridBuilder
    from terachem_box.types.thcfitbox import THCFitBoxParams


def use_thc_for(
    grid: "GridBuilder",
    terms: JKTerms = "jk",
    params: "THCFitBoxParams | None" = None,
) -> IntegralLayer:
    assert terms in ("j", "k", "jk"), f"Invalid THC terms: {terms}"

    @contextmanager
    def use_thc(intw: Integrals) -> Iterator[Integrals]:
        from ..thc import fit_thc, thcfit_default_params

        assert intw.aux_bi is not None, "THC requires an auxiliary basis"
        x, z = fit_thc(
            intw.system,
            intw.bi,
            grid,
            params or thcfit_default_params(),
            pq_thre=intw.opts.pq_thre,
        )
        w = THCIntegralWrapper(asarray(x), asarray(z))
        intw = evolve(intw, exact=intw) if intw.exact is None else intw
        if "j" in terms:
            intw = evolve(intw, j_fock=w.j_fock, j_grad=_Unsupported("THC j_grad"))
        if "k" in terms:
            intw = evolve(
                intw,
                k_fock=w.k_fock,
                k_fock_mo=w.k_fock_mo,
                k_grad=_Unsupported("THC k_grad"),
                k_grad_mo=None,
            )
        yield intw

    return use_thc


@define(slots=False)
class THCIntegralWrapper:
    x: NDArrayf64
    z: NDArrayf64

    def j_fock(
        self,
        density: NDArrayf64,
        fock: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None:
        _no_long_range(scale_long_range)
        d = asarray(density, device_like=self.x)
        a = self.x @ d
        rho = (self.x * a).sum(axis=1)
        c = self.z @ rho
        j = (self.x * c[:, None]).T @ self.x
        fock += scale_full_range * asnumpy(j)

    def k_fock(
        self,
        density: NDArrayf64,
        fock: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
        *,
        symmetric_density: bool = True,
    ) -> None:
        _no_long_range(scale_long_range)
        d = asarray(density, device_like=self.x)
        b = self.x @ d @ self.x.T
        b *= self.z
        k = self.x.T @ (b @ self.x)
        fock += scale_full_range * asnumpy(k)

    def k_fock_mo(
        self,
        orbitals_left: NDArrayf64,
        orbitals_right: NDArrayf64,
        fock: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None:
        _no_long_range(scale_long_range)
        a = self.x @ asarray(orbitals_left, device_like=self.x)
        if orbitals_right is not orbitals_left:
            c = self.x @ asarray(orbitals_right, device_like=self.x)
        else:
            c = a
        b = a @ c.T
        b *= self.z
        k = self.x.T @ (b @ self.x)
        fock += scale_full_range * asnumpy(k)


def _no_long_range(scale_long_range: float) -> None:
    if scale_long_range:
        raise NotImplementedError(
            "THC J/K supports only full-range Coulomb/exchange; "
            "Z carries no range-separation parameter"
        )
