from .converger.diis_impl import DIIS
from .protocol import SCFMethod
from terachem_util.system import System
from terachem_util.linalg import diagonalize_fock, build_density
from terachem_util.integral import IntWrapper
from terachem_util.typing import NDArrayf64, NDArrayf64pair

import numpy as np
from attrs import define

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
    nocc: int

    def prepare_diis(
        _self,
        fock: NDArrayf64,
        den: NDArrayf64,
        s: NDArrayf64,
        x: NDArrayf64,
        cycle: int,
    ) -> tuple[NDArrayf64, NDArrayf64]:
        return fock, DIIS.compute_error(fock, den, s, x)

    def fock2density(
        self, fock: NDArrayf64, x: NDArrayf64, cycle: int
    ) -> tuple[NDArrayf64, NDArrayf64, NDArrayf64]:
        eps, mo_coeff = diagonalize_fock(fock, x)
        den = build_density(mo_coeff, self.nocc, restricted=True)
        return den, eps, mo_coeff


class RHF(RHFBuilder, RHFConverter):
    restricted: ClassVar[bool] = True
    closed_shell: ClassVar[bool] = True


def rhf(
    mol: System,
) -> SCFMethod[NDArrayf64, NDArrayf64]:
    if mol.n_electrons % 2 != 0:
        raise ValueError("RHF requires an even number of electrons")
    nocc = mol.n_electrons // 2
    return RHF(nocc=nocc)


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
    nocc: tuple[int, int]
    mix_angle: float = 0.0

    def prepare_diis(
        _self,
        fock: NDArrayf64pair,
        den: NDArrayf64pair,
        s: NDArrayf64,
        x: NDArrayf64,
        cycle: int,
    ) -> tuple[NDArrayf64pair, NDArrayf64pair]:
        fa, fb = fock
        da, db = den
        err_a = DIIS.compute_error(fa, da, s, x)
        err_b = DIIS.compute_error(fb, db, s, x)
        return fock, (err_a, err_b)

    def fock2density(
        self, fock: NDArrayf64pair, x: NDArrayf64, cycle: int
    ) -> tuple[NDArrayf64pair, NDArrayf64pair, NDArrayf64pair]:
        fa, fb = fock
        eps_a, ca = diagonalize_fock(fa, x)
        eps_b, cb = diagonalize_fock(fb, x)
        na, nb = self.nocc
        if self.mix_angle != 0.0 and cycle == 1:
            UHFConverter._mix_frontier_orbitals(ca, na, self.mix_angle)
        da = build_density(ca, na, restricted=False)
        db = build_density(cb, nb, restricted=False)
        return (da, db), (eps_a, eps_b), (ca, cb)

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


def uhf(
    mol: System,
) -> SCFMethod[NDArrayf64pair, NDArrayf64pair]:
    return UHF(
        nocc=(mol.n_alpha_electrons, mol.n_beta_electrons),
        mix_angle=45.0 if mol.multiplicity == 1 else 0.0,
    )


@define
class ROHFConverter:
    """Restricted Open-shell Hartree-Fock using Roothaan's effective Fock operator.

    Like UHF, operates on spin-separated Fock/density pairs, but diagonalizes a single
    effective Fock to maintain spatial orbital degeneracy.
    """

    nocc: tuple[int, int]
    # cached orbitals for Roothaan effective Fock construction
    _c: NDArrayf64 | None = None

    def prepare_diis(
        self,
        fock: NDArrayf64pair,
        den: NDArrayf64pair,
        s: NDArrayf64,
        x: NDArrayf64,
        cycle: int,
    ) -> tuple[NDArrayf64, NDArrayf64]:
        fa, fb = fock
        da, db = den
        err_a = DIIS.compute_error(fa, da, s, x)
        err_b = DIIS.compute_error(fb, db, s, x)
        if cycle == 1:
            # initialize orbitals from fa
            _, c = diagonalize_fock(fa, x)
        else:
            assert self._c is not None
            c = self._c
        feff = ROHFConverter._build_effective_fock(fa, fb, s, c, self.nocc)
        return feff, err_a + err_b

    def fock2density(
        self, fock: NDArrayf64, x: NDArrayf64, cycle: int
    ) -> tuple[NDArrayf64pair, NDArrayf64pair, NDArrayf64pair]:
        """Diagonalize Roothaan effective Fock to get single orbital set, then build spin densities."""
        eps, c = diagonalize_fock(fock, x)
        # orbitals for the next cycle
        self._c = c

        ndocc, nopen = self.nocc
        nalpha_occ = ndocc + nopen
        da = build_density(c, nalpha_occ, restricted=False)
        db = build_density(c, ndocc, restricted=False)

        # orbitals/energies are duplicated since they're shared
        return (da, db), (eps, eps), (c, c)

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


def rohf(
    mol: System,
) -> SCFMethod[NDArrayf64pair, NDArrayf64]:
    na, nb = mol.n_alpha_electrons, mol.n_beta_electrons
    nocc = (nb, na - nb)
    return ROHF(nocc=nocc)
