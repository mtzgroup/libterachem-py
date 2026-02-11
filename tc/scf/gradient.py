from .protocol import SCFMethod, is_dft, SCFResult, KParams
from .hf import RHFConverter, UHFConverter, ROHFConverter
from .hook import HookRegistry
from terachem_util.integral import IntWrapper
from terachem_util.typing import FockLike, NDArrayf64, NDArrayf64pair
from terachem_util.system import System

from functools import singledispatch
from typing import Any

import numpy as np


def gradient[FockT: FockLike](
    intw: IntWrapper,
    mol: System,
    method: SCFMethod[FockT, Any],
    r: SCFResult[FockT, Any],
    hooks: HookRegistry | None = None,
) -> NDArrayf64:
    natom = len(mol.geometry)
    grad = np.zeros((natom, 3))

    intw.nn_repulsion_grad(grad)
    w = energy_weighted_density(method, r)
    intw.overlap_grad(-w, grad)
    _gradient(method, intw, r.den, grad)
    if hooks:
        hooks.hook_gradient_postrun(method, intw, r.den, grad)
    return grad


@singledispatch
def _gradient[FockT: FockLike](
    method: SCFMethod[FockT, Any],
    intw: IntWrapper,
    den: FockT,
    grad: NDArrayf64,
) -> None:
    raise ValueError(f"Unsupported method: {method.__class__.__name__}")


@_gradient.register(RHFConverter)
def _gradient_closed_shell(
    method: SCFMethod[NDArrayf64, Any],
    intw: IntWrapper,
    den: NDArrayf64,
    grad: NDArrayf64,
) -> None:
    assert method.restricted
    ptgrad = np.zeros_like(grad)
    intw.hcore_grad(den, grad, ptgrad)
    grad += ptgrad
    intw.j_grad(den, den, grad)
    k = get_k_params(method)
    if k:
        intw.k_grad(den, den, grad, True, -0.5 * k.fr, -0.5 * k.lr, k.omega)
    if is_dft(method):
        intw.xc_grad(den * 0.5, grad)


@_gradient.register(UHFConverter)
@_gradient.register(ROHFConverter)
def _gradient_open_shell(
    method: SCFMethod[NDArrayf64pair, Any],
    intw: IntWrapper,
    den: NDArrayf64pair,
    grad: NDArrayf64,
) -> None:
    da, db = den
    d_total = da + db
    ptgrad = np.zeros_like(grad)
    intw.hcore_grad(d_total, grad, ptgrad)
    grad += ptgrad
    intw.j_grad(d_total, d_total, grad)
    k = get_k_params(method)
    if k:
        da2, db2 = da * 2, db * 2
        sym = not method.restricted  # ROHF: gen, UHF: sym
        intw.k_grad(da2, da2, grad, sym, -0.25 * k.fr, -0.25 * k.lr, k.omega)
        intw.k_grad(db2, db2, grad, sym, -0.25 * k.fr, -0.25 * k.lr, k.omega)
    if is_dft(method):
        intw.uxc_grad(da, db, grad)


def get_k_params(method: SCFMethod[Any, Any]) -> KParams:
    if is_dft(method):
        return method.k_params
    return KParams(1.0, 0.0, 0.0)


@singledispatch
def energy_weighted_density[FockT: FockLike, EffFockT: FockLike](
    method: SCFMethod[FockT, EffFockT], r: SCFResult[FockT, EffFockT]
) -> NDArrayf64:
    raise ValueError(f"Unsupported method: {method.__class__.__name__}")


@energy_weighted_density.register(RHFConverter)
def _(method: RHFConverter, r: SCFResult[NDArrayf64, NDArrayf64]) -> NDArrayf64:
    return _build_w(r.mo_coeff, r.mo_energy, method.nocc) * 2.0


@energy_weighted_density.register(UHFConverter)
def _(method: UHFConverter, r: SCFResult[NDArrayf64pair, NDArrayf64pair]) -> NDArrayf64:
    ca, cb = r.mo_coeff
    eps_a, eps_b = r.mo_energy
    na, nb = method.nocc
    return _build_w(ca, eps_a, na) + _build_w(cb, eps_b, nb)


@energy_weighted_density.register(ROHFConverter)
def _(method: ROHFConverter, r: SCFResult[NDArrayf64pair, NDArrayf64]) -> NDArrayf64:
    c = r.mo_coeff
    fa, fb = r.fock
    ndocc, nopen = method.nocc
    na, nb = ndocc + nopen, ndocc
    return _build_w_fock(c, fa, na) + _build_w_fock(c, fb, nb)


def _build_w(c: NDArrayf64, eps: NDArrayf64, nocc: int) -> NDArrayf64:
    c_occ, eps_occ = c[:, :nocc], eps[:nocc]
    return c_occ @ np.diag(eps_occ) @ c_occ.T


def _build_w_fock(c: NDArrayf64, fock: NDArrayf64, nocc: int) -> NDArrayf64:
    c_occ = c[:, :nocc]
    return c @ c.T @ fock @ c_occ @ c_occ.T
