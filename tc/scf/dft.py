from .hf import RHFConverter, UHFConverter, ROHFConverter
from .util import Tabulator
from .protocol import SCFMethod, KParams, DFTLike, DFTSpec, FunctionalInitFn
from terachem_util.dft import (
    setup_functionals as setup_functionals_builtin,
    setup_functionals_libxc,
)
from terachem_util.integral import IntWrapper, k_fock_maybe_mo
from terachem_util.typing import NDArrayf64, NDArrayf64pair, FockLike

import numpy as np
from attrs import define, field

import logging
from functools import partial
from typing import ClassVar, Protocol

logger = logging.getLogger(__name__)


class DFTMethod[FockT: FockLike, EffFockT: FockLike](
    SCFMethod[FockT, EffFockT], DFTLike, Protocol
):
    pass


@define(slots=False)
class RKSBuilder:
    setup_functionals: FunctionalInitFn
    k_params: KParams
    _tab: Tabulator = field(init=False)

    def _hook_scf_prerun(self, tab: Tabulator) -> None:
        self.setup_functionals(polarized=False)
        tab.add_field(e_xc=("XC Energy", "{:16.10f}"), after="e")
        self._tab = tab

    def build_fock(
        self,
        intw: IntWrapper,
        den: NDArrayf64,
        hcore: NDArrayf64,
        return_energy: bool = True,
        *,
        orbitals: NDArrayf64 | None = None,
    ) -> tuple[NDArrayf64, float]:
        fock = np.copy(hcore)
        intw.j_fock(den, fock, 1.0)
        if self.k_params:
            fr, lr, omega = self.k_params.fr, self.k_params.lr, self.k_params.omega
            k_fock_maybe_mo(intw, den, orbitals, fock, -0.5 * fr, -0.5 * lr, omega)
        energy = 0.0
        if return_energy:
            energy = float(np.einsum("pq,pq->", fock + hcore, den)) / 2
        e_xc, nelec = intw.xc_fock(den * 0.5, fock)
        self._tab.add_value(e_xc=e_xc)
        if return_energy:
            energy += e_xc
        return fock, energy


@define(slots=False)
class RKS(RHFConverter, RKSBuilder):
    restricted: ClassVar[bool] = True
    closed_shell: ClassVar[bool] = True
    with_xc: ClassVar[bool] = True


def rks(spec: DFTSpec) -> DFTMethod[NDArrayf64, NDArrayf64]:
    return RKS(spec.setup_functionals, spec.k_params)


@define(slots=False)
class SpinKSFockBuilder:
    """Builds spin-separated Fock matrices (shared by UKS and ROKS)."""

    setup_functionals: FunctionalInitFn
    k_params: KParams
    _tab: Tabulator = field(init=False)

    def _hook_scf_prerun(self, tab: Tabulator) -> None:
        self.setup_functionals(polarized=True)
        tab.add_field(e_xc=("XC Energy", "{:16.10f}"), after="e")
        self._tab = tab

    def build_fock(
        self,
        intw: IntWrapper,
        den: NDArrayf64pair,
        hcore: NDArrayf64,
        return_energy: bool = True,
        *,
        orbitals: NDArrayf64pair | None = None,
    ) -> tuple[NDArrayf64pair, float]:
        da, db = den
        ga, gb = orbitals or (None, None)
        dtot = da + db
        fa = np.copy(hcore)
        intw.j_fock(dtot, fa, 1.0)
        fb = np.copy(fa)
        if self.k_params:
            fr, lr, omega = self.k_params.fr, self.k_params.lr, self.k_params.omega
            k_fock_maybe_mo(intw, da, ga, fa, -fr, -lr, omega)
            k_fock_maybe_mo(intw, db, gb, fb, -fr, -lr, omega)
        energy = 0.0
        if return_energy:
            ea = np.einsum("pq,pq->", fa + hcore, da)
            eb = np.einsum("pq,pq->", fb + hcore, db)
            energy = 0.5 * float(ea + eb)
        e_xc, nelec = intw.uxc_fock(da, db, fa, fb)
        self._tab.add_value(e_xc=e_xc)
        if return_energy:
            energy += e_xc
        return (fa, fb), energy


@define(slots=False)
class UKS(UHFConverter, SpinKSFockBuilder):
    restricted: ClassVar[bool] = False
    closed_shell: ClassVar[bool] = False
    with_xc: ClassVar[bool] = True


def uks(
    spec: DFTSpec, mix_angle: float | None = None
) -> DFTMethod[NDArrayf64pair, NDArrayf64pair]:
    return UKS(spec.setup_functionals, spec.k_params, mix_angle=mix_angle)


@define(slots=False)
class ROKS(ROHFConverter, SpinKSFockBuilder):
    restricted: ClassVar[bool] = True
    closed_shell: ClassVar[bool] = False
    with_xc: ClassVar[bool] = True


def roks(spec: DFTSpec) -> DFTMethod[NDArrayf64pair, NDArrayf64]:
    return ROKS(spec.setup_functionals, spec.k_params)


def functional(name: str) -> DFTSpec:
    k = KParams()
    # fmt: off
    match name:
        case "blyp":
            fxnls = [("slaterx", 1.0), ("beckex", 1.0), ("lypc", 1.0)]
        case "b3lyp":
            fxnls = [("slaterx", 0.8), ("beckex", 0.72), ("lypc", 0.81), ("vwn1lc", 0.19)]
            k.fr = 0.2
        case "camb3lyp":
            mu = 0.33
            fxnls = [("slaterx", 0.35), ("beckex", 0.35), ("beckemux", 0.46, mu), ("lypc", 0.81), ("vwn5lc", 0.19)]
            k.fr, k.lr, k.omega = 0.19, 0.46, mu
        case "wb97":
            fxnls = [("wb97", 1.0)]
            k.lr, k.omega = 1.0, 0.4
        case "wb97x":
            fxnls = [("wb97x", 1.0)]
            k.lr, k.fr, k.omega = 0.842294, 0.157706, 0.3
        case "wb97xd3":
            fxnls = [("wb97xd3", 1.0)]
            k.lr, k.fr, k.omega = 0.804272, 0.195728, 0.25
        case "wb97xvd3":
            fxnls = [("wb97xvd3", 1.0)]
            k.lr, k.fr, k.omega = 1 - 0.167, 0.167, 0.3
        case _:
            raise ValueError(f"Unknown functional: {name}")
    # fmt: on
    return DFTSpec(lambda *, polarized: setup_functionals_builtin(*fxnls), k)


def functional_libxc(name: str) -> DFTSpec:
    k = KParams()
    mgga = False
    # fmt: off
    match name:
        case "pbe":
            fxnls = [(101, 1.0), (130, 1.0)]                # GGA_X_PBE, GGA_C_PBE
        case "blyp":
            fxnls = [(106, 1.0), (131, 1.0)]                # GGA_X_B88, GGA_C_LYP
        case "b3lyp":
            fxnls = [(402, 1.0)]                            # HYB_GGA_XC_B3LYP
            k.fr = 0.20
        case "pbe0":
            fxnls = [(406, 1.0)]                            # HYB_GGA_XC_PBEH
            k.fr = 0.25
        case "scan":
            fxnls = [(263, 1.0), (267, 1.0)]                # MGGA_X_SCAN, MGGA_C_SCAN
            mgga = True
        case "tpss":
            fxnls = [(202, 1.0), (231, 1.0)]                # MGGA_X_TPSS, MGGA_C_TPSS
            mgga = True
        case "camb3lyp":
            fxnls = [(433, 1.0, 0.33, -0.46)]               # HYB_GGA_XC_CAM_B3LYP
            k.fr, k.lr, k.omega = 0.19, 0.46, 0.33
        case "wb97x":
            fxnls = [(464, 1.0, 0.30, -0.842294)]           # HYB_GGA_XC_WB97X
            k.fr, k.lr, k.omega = 0.157706, 0.842294, 0.30
        case _:
            raise ValueError(f"Unknown libxc functional: {name}")
    # fmt: on
    return DFTSpec(partial(setup_functionals_libxc, *fxnls, contains_mgga=mgga), k)
