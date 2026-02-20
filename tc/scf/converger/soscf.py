from .soscf_impl import (
    BFGS,
    compute_grad,
    compute_grad_rohf,
    compute_hess,
    build_rotation_matrix,
)
from .diis import DIIS
from .protocol import ConvergerResult, SCFContext
from ..util import Tabulator
from ..hf import RHFConverter, UHFConverter, ROHFConverter
from ..protocol import SCFMethod
from terachem_util.typing import FockLike, NDArrayf64, NDArrayf64pair

import numpy as np
from attrs import define, field, Factory

from functools import singledispatch
from typing import Any


@define
class SOSCF[FockT: FockLike, EffFockT: FockLike]:
    """Second-Order SCF (SOSCF) converger.
    Uses L-BFGS optimization of orbital rotation parameters.
    """

    bfgs: BFGS = field(init=False)
    mo_prev: tuple[EffFockT, EffFockT] | None = field(init=False)
    _diis_enabled: bool = field(init=False)
    diis: DIIS[FockT, EffFockT] | None = Factory(DIIS)
    diis_switch_thre: float = 0.1
    "switch from DIIS to SOSCF when max grad < this threshold"
    diis_switch_miniter: int = 4
    "minimum number of DIIS iterations before switching to SOSCF"
    conv_thre: float = 1.0e-6
    timing: bool = False

    def _hook_scf_prerun(self, tab: Tabulator) -> None:
        tab.add_field(max_grad=("Max grad", "{:13.10f}"), after="iter")
        if self.diis is not None:
            tab.add_field(dmax=("DIIS error", "{:13.10f}"), after="max_grad")
        if self.timing:
            tab.add_field(
                t_soscf=("SOSCF", "{:5.2f}"), t_diag=("Diag", "{:5.2f}"), after="t"
            )

    def reset(self) -> None:
        self.bfgs = BFGS()
        self.mo_prev = None
        self._diis_enabled = self.diis is not None
        if self.diis is not None:
            self.diis.reset()

    def step(
        self,
        ctx: SCFContext[FockT, EffFockT],
        fock: FockT,
        energy: float,
        den: FockT,
        cycle: int,
        tab: Tabulator,
    ) -> ConvergerResult[FockT, EffFockT]:
        method, s, x = ctx
        fock_d = method.effective_fock(fock, s, x, cycle)

        if self.mo_prev is None:
            # First cycle: no previous MO, do standard diagonalization
            with tab.add_timing("t_diag"):
                eps, mo_coeff = method.diagonalize(fock_d, x)
                den_p = method.build_density(mo_coeff, cycle)
            self.mo_prev = (eps, mo_coeff)
            return ConvergerResult(
                den=den_p, mo_energy=eps, mo_coeff=mo_coeff, converged=False
            )

        eps_prev, mo_coeff_prev = self.mo_prev
        with tab.add_timing("t_soscf"):
            grad = compute_gradient(method, fock_d, mo_coeff_prev)
            max_grad = float(np.max(np.abs(grad)))
            tab.add_value(max_grad=max_grad)
        if self._diis_enabled and (
            cycle <= self.diis_switch_miniter or max_grad > self.diis_switch_thre
        ):
            assert self.diis is not None
            r = self.diis.step(ctx, fock, energy, den, cycle, tab)
            self.mo_prev = (r.mo_energy, r.mo_coeff)
            return r
        self._diis_enabled = False  # never switch back
        with tab.add_timing("t_soscf"):
            hess = compute_hessian(method, eps_prev)
            kappa = self.bfgs.update(grad, hess)
            mo_coeff = rotate_orbitals(method, mo_coeff_prev, kappa)

        with tab.add_timing("t_diag"):
            eps, _ = method.diagonalize(fock_d, x)
            den_p = method.build_density(mo_coeff, cycle)

        self.mo_prev = (eps, mo_coeff)
        return ConvergerResult(
            den=den_p,
            mo_energy=eps,
            mo_coeff=mo_coeff,
            converged=max_grad < self.conv_thre,
        )


@singledispatch
def compute_gradient[EFT: FockLike](
    method: SCFMethod[Any, EFT], fock: EFT, mo_coeff: EFT
) -> NDArrayf64:
    raise NotImplementedError(f"Unsupported method: {method.__class__.__name__}")


@compute_gradient.register(RHFConverter)
def _(method: RHFConverter, fock: NDArrayf64, mo_coeff: NDArrayf64) -> NDArrayf64:
    return compute_grad(fock, mo_coeff, method.nocc)


@compute_gradient.register(UHFConverter)
def _(
    method: UHFConverter, fock: NDArrayf64pair, mo_coeff: NDArrayf64pair
) -> NDArrayf64:
    (fa, fb), (ca, cb), (na, nb) = fock, mo_coeff, method.nocc
    return np.concatenate([compute_grad(fa, ca, na), compute_grad(fb, cb, nb)])


@compute_gradient.register(ROHFConverter)
def _(method: ROHFConverter, fock: NDArrayf64, mo_coeff: NDArrayf64) -> NDArrayf64:
    ndocc, nopen = method.nocc
    return compute_grad_rohf(fock, mo_coeff, ndocc, nopen)


@singledispatch
def compute_hessian[EFT: FockLike](
    method: SCFMethod[Any, EFT], mo_energy: EFT
) -> NDArrayf64:
    raise NotImplementedError(f"Unsupported method: {method.__class__.__name__}")


@compute_hessian.register(RHFConverter)
def _(method: RHFConverter, mo_energy: NDArrayf64) -> NDArrayf64:
    return compute_hess(mo_energy, method.nocc)


@compute_hessian.register(UHFConverter)
def _(method: UHFConverter, mo_energy: NDArrayf64pair) -> NDArrayf64:
    (epsa, epsb), (na, nb) = mo_energy, method.nocc
    return np.concatenate([compute_hess(epsa, na), compute_hess(epsb, nb)])


@compute_hessian.register(ROHFConverter)
def _(method: ROHFConverter, mo_energy: NDArrayf64) -> NDArrayf64:
    ndocc, nopen = method.nocc
    na, nb = ndocc + nopen, ndocc
    hess = compute_hess(mo_energy, nb)  # docc-{socc+virt} block
    if nopen > 0:
        hess_sv = compute_hess(mo_energy, na, n_start=nb)  # socc-virt block
        hess = np.concatenate([hess, hess_sv])
    return hess


@singledispatch
def rotate_orbitals[EFT: FockLike](
    method: SCFMethod[Any, EFT], mo_coeff: EFT, kappa: NDArrayf64
) -> EFT:
    raise NotImplementedError(f"Unsupported method: {method.__class__.__name__}")


@rotate_orbitals.register(RHFConverter)
def _(method: RHFConverter, mo_coeff: NDArrayf64, kappa: NDArrayf64) -> NDArrayf64:
    _, nmo = mo_coeff.shape
    r = build_rotation_matrix(kappa, method.nocc, nmo)
    return mo_coeff @ r


@rotate_orbitals.register(UHFConverter)
def _(
    method: UHFConverter, mo_coeff: NDArrayf64pair, kappa: NDArrayf64
) -> NDArrayf64pair:
    (ca, cb), (na, nb) = mo_coeff, method.nocc
    _, nmo = ca.shape
    dim_a = na * (nmo - na)
    ra = build_rotation_matrix(kappa[:dim_a], na, nmo)
    rb = build_rotation_matrix(kappa[dim_a:], nb, nmo)
    return ca @ ra, cb @ rb


@rotate_orbitals.register(ROHFConverter)
def _(method: ROHFConverter, mo_coeff: NDArrayf64, kappa: NDArrayf64) -> NDArrayf64:
    ndocc, nopen = method.nocc
    _, nmo = mo_coeff.shape
    r = build_rotation_matrix(kappa, ndocc, nmo, nopen=nopen)
    return mo_coeff @ r
