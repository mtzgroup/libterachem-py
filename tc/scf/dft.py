from .hf import RHFConverter, UHFConverter, ROHFConverter
from .util import Tabulator
from .protocol import DFTMethod
from terachem_util.dft import (
    setup_functionals as setup_functionals_builtin,
    setup_functionals_libxc,
)
from terachem_util.integral import (
    IntWrapper,
    Integrals,
    KParams,
    XCFunctional,
    k_fock_maybe_mo,
)
from terachem_util.integral.dftbox import use_dft
from terachem_util.typing import NDArrayf64, NDArrayf64pair

import numpy as np
from attrs import define, evolve, field

import logging
from contextlib import contextmanager, AbstractContextManager
from collections.abc import Iterator
from typing import ClassVar

logger = logging.getLogger(__name__)


@define(slots=False)
class RKSBuilder:
    functional: XCFunctional
    _tab: Tabulator = field(init=False)

    def use_functional(self, intw: Integrals) -> AbstractContextManager[Integrals]:
        return self.functional(intw, polarized=False)

    def _hook_scf_prerun(self, tab: Tabulator) -> None:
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
        if k := intw.k_params:
            fr, lr, omega = -0.5 * k.fr, -0.5 * k.lr, k.omega
            k_fock_maybe_mo(intw, den, orbitals, fock, fr, lr, omega)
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


def rks(functional: XCFunctional) -> DFTMethod[NDArrayf64, NDArrayf64]:
    return RKS(functional)


@define(slots=False)
class SpinKSFockBuilder:
    """Builds spin-separated Fock matrices (shared by UKS and ROKS)."""

    functional: XCFunctional
    _tab: Tabulator = field(init=False)

    def use_functional(self, intw: Integrals) -> AbstractContextManager[Integrals]:
        return self.functional(intw, polarized=True)

    def _hook_scf_prerun(self, tab: Tabulator) -> None:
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
        if k := intw.k_params:
            fr, lr, omega = -k.fr, -k.lr, k.omega
            k_fock_maybe_mo(intw, da, ga, fa, fr, lr, omega)
            k_fock_maybe_mo(intw, db, gb, fb, fr, lr, omega)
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


def uks(
    functional: XCFunctional, mix_angle: float | None = None
) -> DFTMethod[NDArrayf64pair, NDArrayf64pair]:
    return UKS(functional, mix_angle=mix_angle)


@define(slots=False)
class ROKS(ROHFConverter, SpinKSFockBuilder):
    restricted: ClassVar[bool] = True
    closed_shell: ClassVar[bool] = False


def roks(functional: XCFunctional) -> DFTMethod[NDArrayf64pair, NDArrayf64]:
    return ROKS(functional)


def functional(name: str) -> XCFunctional:
    k = KParams(0.0)
    # fmt: off
    match name:
        case "blyp":
            fxnls = [("slaterx", 1.0), ("beckex", 1.0), ("lypc", 1.0)]
        case "b3lyp":
            fxnls = [("slaterx", 0.8), ("beckex", 0.72), ("lypc", 0.81), ("vwn1lc", 0.19)]
            k = KParams(fr=0.2)
        case "camb3lyp":
            mu = 0.33
            fxnls = [("slaterx", 0.35), ("beckex", 0.35), ("beckemux", 0.46, mu), ("lypc", 0.81), ("vwn5lc", 0.19)]
            k = KParams(fr=0.19, lr=0.46, omega=mu)
        case "wb97":
            fxnls = [("wb97", 1.0)]
            k = KParams(fr=0.0, lr=1.0, omega=0.4)
        case "wb97x":
            fxnls = [("wb97x", 1.0)]
            k = KParams(fr=0.157706, lr=0.842294, omega=0.3)
        case "wb97xd3":
            fxnls = [("wb97xd3", 1.0)]
            k = KParams(fr=0.195728, lr=0.804272, omega=0.25)
        case "wb97xvd3":
            fxnls = [("wb97xvd3", 1.0)]
            k = KParams(fr=0.167, lr=1 - 0.167, omega=0.3)
        case _:
            raise ValueError(f"Unknown functional: {name}")
    # fmt: on

    @contextmanager
    def _use_xc(intw: Integrals, *, polarized: bool) -> Iterator[Integrals]:
        with use_dft(intw) as intw_dft:
            setup_functionals_builtin(*fxnls)
            yield evolve(intw_dft, k_params=k)

    return _use_xc


def functional_libxc(name: str) -> XCFunctional:
    k = KParams(0.0)
    mgga = False
    # fmt: off
    match name:
        case "pbe":
            fxnls = [(101, 1.0), (130, 1.0)]                # GGA_X_PBE, GGA_C_PBE
        case "blyp":
            fxnls = [(106, 1.0), (131, 1.0)]                # GGA_X_B88, GGA_C_LYP
        case "b3lyp":
            fxnls = [(402, 1.0)]                            # HYB_GGA_XC_B3LYP
            k = KParams(fr=0.20)
        case "pbe0":
            fxnls = [(406, 1.0)]                            # HYB_GGA_XC_PBEH
            k = KParams(fr=0.25)
        case "scan":
            fxnls = [(263, 1.0), (267, 1.0)]                # MGGA_X_SCAN, MGGA_C_SCAN
            mgga = True
        case "tpss":
            fxnls = [(202, 1.0), (231, 1.0)]                # MGGA_X_TPSS, MGGA_C_TPSS
            mgga = True
        case "camb3lyp":
            fxnls = [(433, 1.0, 0.33, -0.46)]               # HYB_GGA_XC_CAM_B3LYP
            k = KParams(fr=0.19, lr=0.46, omega=0.33)
        case "wb97x":
            fxnls = [(464, 1.0, 0.30, -0.842294)]           # HYB_GGA_XC_WB97X
            k = KParams(fr=0.157706, lr=0.842294, omega=0.30)
        case _:
            raise ValueError(f"Unknown libxc functional: {name}")
    # fmt: on

    @contextmanager
    def _use_xc(intw: Integrals, *, polarized: bool) -> Iterator[Integrals]:
        with use_dft(intw) as intw_dft:
            setup_functionals_libxc(*fxnls, polarized=polarized, contains_mgga=mgga)
            yield evolve(intw_dft, k_params=k)

    return _use_xc
