from .protocol import SCFMethod
from terachem_util.linalg import diagonalize_fock, build_density
from terachem_util.integral import IntWrapper
from terachem_util.typing import NDArrayf64, NDArrayf64pair

import numpy as np
from attrs import define, field

import logging
from typing import ClassVar

logger = logging.getLogger(__name__)


class RHFBuilder:
    def build_fock(
        _self,
        intw: IntWrapper,
        den: NDArrayf64,
        hcore: NDArrayf64,
        return_energy: bool = True,
    ) -> tuple[NDArrayf64, float]:
        fock = np.copy(hcore)
        intw.j_fock(den, fock, 1.0)
        intw.k_fock(den, fock, -0.5)
        energy = 0.0
        if return_energy:
            energy = float(np.einsum("pq,pq->", fock + hcore, den)) / 2
        return fock, energy


@define
class RHFConverter:
    nocc: int = field(init=False)

    def resolve_occupation(self, n_alpha: int, n_beta: int) -> None:
        if n_alpha != n_beta:
            raise ValueError(
                "Restricted closed-shell method requires an even number of electrons"
            )
        self.nocc = n_alpha

    def effective_fock(_self, fock: NDArrayf64, s, x, cycle) -> NDArrayf64:
        return fock

    def diagonalize(
        _self, fock: NDArrayf64, x: NDArrayf64
    ) -> tuple[NDArrayf64, NDArrayf64]:
        return diagonalize_fock(fock, x)

    def build_density(self, mo_coeff: NDArrayf64, cycle: int) -> NDArrayf64:
        return build_density(mo_coeff, self.nocc, restricted=True)


class RHF(RHFBuilder, RHFConverter):
    restricted: ClassVar[bool] = True
    closed_shell: ClassVar[bool] = True


def rhf() -> SCFMethod[NDArrayf64, NDArrayf64]:
    return RHF()


class SpinFockBuilder:
    """Builds spin-separated Fock matrices (shared by UHF and ROHF)."""

    def build_fock(
        _self,
        intw: IntWrapper,
        den: NDArrayf64pair,
        hcore: NDArrayf64,
        return_energy: bool = True,
    ) -> tuple[NDArrayf64pair, float]:
        # F_alpha = H + J(D_total) - K(D_alpha)
        # F_beta  = H + J(D_total) - K(D_beta)
        da, db = den
        dtot = da + db
        fa = np.copy(hcore)
        intw.j_fock(dtot, fa, 1.0)
        fb = np.copy(fa)
        intw.k_fock(da, fa, -1.0)
        intw.k_fock(db, fb, -1.0)
        energy = 0.0
        if return_energy:
            # E = 0.5 * Tr[(H + F_a) * D_a + (H + F_b) * D_b] + E_nuc
            ea = np.einsum("pq,pq->", fa + hcore, da)
            eb = np.einsum("pq,pq->", fb + hcore, db)
            energy = 0.5 * float(ea + eb)
        return (fa, fb), energy


@define
class UHFConverter:
    mix_angle: float | None = None
    nocc: tuple[int, int] = field(init=False)

    def resolve_occupation(self, n_alpha: int, n_beta: int) -> None:
        self.nocc = (n_alpha, n_beta)
        if self.mix_angle is None:
            self.mix_angle = 45.0 if n_alpha == n_beta else 0.0

    def effective_fock(_self, fock: NDArrayf64pair, s, x, cycle) -> NDArrayf64pair:
        return fock

    def diagonalize(
        _self, fock: NDArrayf64pair, x: NDArrayf64
    ) -> tuple[NDArrayf64pair, NDArrayf64pair]:
        fa, fb = fock
        eps_a, ca = diagonalize_fock(fa, x)
        eps_b, cb = diagonalize_fock(fb, x)
        return (eps_a, eps_b), (ca, cb)

    def build_density(self, mo_coeff: NDArrayf64pair, cycle: int) -> NDArrayf64pair:
        ca, cb = mo_coeff
        na, nb = self.nocc
        if self.mix_angle and self.mix_angle != 0.0 and cycle == 1:
            UHFConverter._mix_frontier_orbitals(ca, na, self.mix_angle)
        da = build_density(ca, na, restricted=False)
        db = build_density(cb, nb, restricted=False)
        return da, db

    @staticmethod
    def _mix_frontier_orbitals(ca: NDArrayf64, na: int, mix_angle: float):
        """We are rotating the alpha HOMO/LUMO pair to make sure it is not the
        same as the beta HOMO/LUMO pair. The point here is that we want to break
        spin symmetry (i.e., if this is a set of orbitals which are RHF-like, they
        will no longer be so). If we do not break symmetry "by force," an RHF-like
        guess will never break symmetry on its own.
        """
        logger.info(f" Rotate HOMO and LUMO by {mix_angle} degrees")
        theta = np.deg2rad(mix_angle)
        cos_theta, sin_theta = np.cos(theta), np.sin(theta)
        R = np.array([[cos_theta, -sin_theta], [sin_theta, cos_theta]], dtype=ca.dtype)
        ihomo, ilumo = na - 1, na
        ca[:, [ihomo, ilumo]] @= R


class UHF(SpinFockBuilder, UHFConverter):
    restricted: ClassVar[bool] = False
    closed_shell: ClassVar[bool] = False


def uhf(mix_angle: float | None = None) -> SCFMethod[NDArrayf64pair, NDArrayf64pair]:
    return UHF(mix_angle=mix_angle)


@define
class ROHFConverter:
    """Restricted Open-shell Hartree-Fock using Roothaan's effective Fock operator.

    Like UHF, operates on spin-separated Fock/density pairs, but diagonalizes a single
    effective Fock to maintain spatial orbital degeneracy.
    """

    # cached orbitals for Roothaan effective Fock construction
    _c: NDArrayf64 | None = None
    nocc: tuple[int, int] = field(init=False)

    def resolve_occupation(self, n_alpha: int, n_beta: int) -> None:
        self.nocc = (n_beta, n_alpha - n_beta)

    def effective_fock(
        self,
        fock: NDArrayf64pair,
        s: NDArrayf64,
        x: NDArrayf64,
        cycle: int,
    ) -> NDArrayf64:
        fa, fb = fock
        if cycle == 1:
            # initialize orbitals from fa
            _, c = diagonalize_fock(fa, x)
        else:
            assert self._c is not None
            c = self._c
        feff = ROHFConverter._build_effective_fock(fa, fb, s, c, self.nocc)
        return feff

    def diagonalize(
        _self, fock: NDArrayf64, x: NDArrayf64
    ) -> tuple[NDArrayf64, NDArrayf64]:
        return diagonalize_fock(fock, x)

    def build_density(self, mo_coeff: NDArrayf64, cycle: int) -> NDArrayf64pair:
        # orbitals for the next cycle
        self._c = mo_coeff
        ndocc, nopen = self.nocc
        nalpha_occ = ndocc + nopen
        da = build_density(mo_coeff, nalpha_occ, restricted=False)
        db = build_density(mo_coeff, ndocc, restricted=False)
        return da, db

    @staticmethod
    def _build_effective_fock(
        fa: NDArrayf64,
        fb: NDArrayf64,
        s: NDArrayf64,
        c: NDArrayf64,
        nocc: tuple[int, int],
    ) -> NDArrayf64:
        """Build Roothaan effective Fock from spin Focks."""
        ndocc, nopen = nocc
        nbf = c.shape[0]

        # Transform to MO basis
        fa_mo = c.T @ fa @ c
        fb_mo = c.T @ fb @ c

        # Build Roothaan effective Fock in MO basis
        feff_mo = 0.5 * (fa_mo + fb_mo)

        if nopen > 0:
            d0, d1 = 0, ndocc
            s0, s1 = ndocc, ndocc + nopen
            v0, v1 = ndocc + nopen, nbf

            # docc <-> socc blocks from Fb
            feff_mo[d0:d1, s0:s1] = fb_mo[d0:d1, s0:s1]
            feff_mo[s0:s1, d0:d1] = fb_mo[s0:s1, d0:d1]

            # socc <-> virt blocks from Fa
            feff_mo[s0:s1, v0:v1] = fa_mo[s0:s1, v0:v1]
            feff_mo[v0:v1, s0:s1] = fa_mo[v0:v1, s0:s1]

        # Transform back to AO basis
        feff = s @ c @ feff_mo @ c.T @ s
        return 0.5 * (feff + feff.T)  # enforce symmetry


class ROHF(SpinFockBuilder, ROHFConverter):
    restricted: ClassVar[bool] = True
    closed_shell: ClassVar[bool] = False


def rohf() -> SCFMethod[NDArrayf64pair, NDArrayf64]:
    return ROHF()
