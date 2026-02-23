from .orbital_step_impl import OrbitalStepBlocks, OrbitalStepLayout
from .tensor_ops import build_jpi
from ..ci import CIResult
from ..integrals import CASSCFIntegrals
from ..protocol import MOPartition
from terachem_util.integral import IntWrapper
from terachem_util.typing import NDArrayf64

import numpy as np
from attrs import define, frozen

from typing import Callable


@frozen
class AHOrbitalHessianComponents:
    opdm: NDArrayf64
    mitju: NDArrayf64
    mitua: NDArrayf64
    mtaub: NDArrayf64
    mat: NDArrayf64
    mit: NDArrayf64
    mij: NDArrayf64
    mab: NDArrayf64
    preconditioner_diag: NDArrayf64


def build_orbital_hessian_components(
    intw: IntWrapper,
    mo_coeff: NDArrayf64,
    integrals: CASSCFIntegrals,
    ci_result: CIResult,
    mo: MOPartition,
    ktupq_cache: "KtupqCache",
) -> AHOrbitalHessianComponents:
    nc, na = mo.n_closed, mo.n_active
    v_tumn = integrals.v_tumn
    v_tupq, k_tupq = _build_full_active_pair_jk_tensors(
        intw, mo_coeff, mo, v_tumn, ktupq_cache
    )
    m_tupq = _build_mtupq(v_tupq, k_tupq, ci_result.tpdm, na)
    h_frz = integrals.h_frz
    g_pq = _build_gpq_from_full_tensors(v_tupq, k_tupq, ci_result.opdm)
    f_pq = h_frz + g_pq
    h_pi = h_frz[:, nc : nc + na] @ ci_result.opdm
    j_pi = build_jpi(mo_coeff, na, ci_result.tpdm, integrals.v_tumv)
    opdm = ci_result.opdm

    mitju, mitua, mtaub = _two_electron_orbital_hessian_blocks(
        v_tupq, k_tupq, m_tupq, h_frz, f_pq, h_pi, j_pi, opdm, mo
    )
    mat, mit, mij, mab = _one_electron_orbital_hessian_blocks(f_pq, h_pi, j_pi, mo)
    precond = _build_orbital_preconditioner_diag(mitju, mtaub, mij, mab, mo)

    return AHOrbitalHessianComponents(
        opdm=opdm,
        mitju=mitju,
        mitua=mitua,
        mtaub=mtaub,
        mat=mat,
        mit=mit,
        mij=mij,
        mab=mab,
        preconditioner_diag=precond,
    )


def _one_electron_orbital_hessian_blocks(
    f_pq: NDArrayf64,
    h_pi: NDArrayf64,
    j_pi: NDArrayf64,
    mo: MOPartition,
) -> tuple[NDArrayf64, NDArrayf64, NDArrayf64, NDArrayf64]:
    clsd, acti, virt = mo.space

    # (virtual_a, active_t)
    mat = 4.0 * f_pq[virt, acti] - j_pi[virt, :] - h_pi[virt, :]
    # (closed_i, active_t)
    mit = -2.0 * f_pq[acti, clsd].T - j_pi[clsd, :] - h_pi[clsd, :]
    # (closed_i, closed_j)
    mij = 4.0 * f_pq[clsd, clsd]
    # (virtual_a, virtual_b)
    mab = 4.0 * f_pq[virt, virt]
    return mat, mit, mij, mab


def _two_electron_orbital_hessian_blocks(
    v_tupq: NDArrayf64,
    k_tupq: NDArrayf64,
    m_tupq: NDArrayf64,
    h_frz: NDArrayf64,
    f_pq: NDArrayf64,
    h_pi: NDArrayf64,
    j_pi: NDArrayf64,
    opdm: NDArrayf64,
    mo: MOPartition,
) -> tuple[NDArrayf64, NDArrayf64, NDArrayf64]:
    nc, na, nv = mo.n_closed, mo.n_active, mo.n_virtual
    clsd, acti, virt = mo.space

    # each entry is (active_t, active_u, mo_p, mo_q)
    V, K, M = v_tupq, k_tupq, m_tupq

    D = opdm
    Gamma = np.eye(na, dtype=np.float64) - D

    # Diagonal shifts, vectorized over active pairs
    j_aa, h_aa = j_pi[acti, :], h_pi[acti, :]
    hg_aa = f_pq[acti, acti]
    jp_sym = j_aa.T + j_aa
    hp_sym = h_aa + h_aa.T
    mitju_shift = -0.5 * jp_sym + 2.0 * hg_aa - 0.5 * hp_sym
    mtaub_shift = -0.5 * jp_sym - 0.5 * hp_sym

    idx_a, idx_c, idx_v = np.arange(na), np.arange(nc), np.arange(nv)

    # mitju: (closed_i-active_t, closed_j-active_u)
    Kc, Vc, Mc = K[:, :, clsd, clsd], V[:, :, clsd, clsd], M[:, :, clsd, clsd]
    # T1[v,u,i,j] = -4K[v,u,i,j] + K[u,v,i,j] - V[v,u,i,j]
    T1 = -4.0 * Kc + Kc.transpose(1, 0, 2, 3) - Vc
    # T2[t,v,i,j] = -4K[t,v,i,j] + K[v,t,i,j] - V[v,t,i,j]
    T2 = -4.0 * Kc + Kc.transpose(1, 0, 2, 3) - Vc.transpose(1, 0, 2, 3)
    _mtuij = (
        np.einsum("tu,ij->tuij", D, h_frz[clsd, clsd])
        + Mc
        + np.einsum("tv,vuij->tuij", Gamma, T1)
        + np.einsum("uv,tvij->tuij", Gamma, T2)
    )
    _mtuij[idx_a, idx_a] -= 2.0 * f_pq[clsd, clsd]
    _mtuij[:, :, idx_c, idx_c] += mitju_shift[:, :, np.newaxis]
    mitju = _mtuij.transpose(2, 0, 3, 1).reshape(nc * na, nc * na)

    # mitua: (closed_i-active_t, active_u-virtual_a)
    Ka, Va, Ma = K[:, :, clsd, virt], V[:, :, clsd, virt], M[:, :, clsd, virt]
    # T3[t,v,i,a] = 4K[t,v,i,a] - K[v,t,i,a] + V[v,t,i,a]
    T3 = 4.0 * Ka - Ka.transpose(1, 0, 2, 3) + Va.transpose(1, 0, 2, 3)
    _mtuia = (
        np.einsum("tu,ai->tuia", D, h_frz[virt, clsd])
        + Ma
        + np.einsum("uv,tvia->tuia", D, T3)
    )
    _mtuia[idx_a, idx_a] -= f_pq[virt, clsd].T
    mitua = _mtuia.transpose(2, 0, 1, 3).reshape(nc * na, na * nv)

    # mtaub: (active_t-virtual_a, active_u-virtual_b)
    Mvv = M[:, :, virt, virt]
    _mtuab = np.einsum("tu,ab->tuab", D, h_frz[virt, virt]) + Mvv
    _mtuab[:, :, idx_v, idx_v] += mtaub_shift[:, :, np.newaxis]
    mtaub = _mtuab.transpose(0, 2, 1, 3).reshape(na * nv, na * nv)

    return mitju, mitua, mtaub


def build_orbital_sigma_matvec_from_components(
    intw: IntWrapper,
    mo_coeff: NDArrayf64,
    components: AHOrbitalHessianComponents,
    mo: MOPartition,
    jk_cache: tuple["JKCache", "JKCache"],
) -> Callable[[NDArrayf64], NDArrayf64]:
    opdm = components.opdm
    na, nmo = mo.n_active, mo.nmo
    layout = OrbitalStepLayout.from_mo(mo)

    gm = (2.0 * np.eye(na, dtype=np.float64) - opdm) if na > 0 else np.zeros((0, 0))
    clsd, acti, virt = mo.space

    jk_cache_l, jk_cache_ld = jk_cache

    def _matvec(x: NDArrayf64) -> NDArrayf64:
        lit, lia, lta = OrbitalStepBlocks(x, layout)
        lit_flat, lta_flat = lit.ravel(), lta.ravel()  # 1D aliases for 2D arrays

        # Trial density matrices in MO basis:
        #   l_mo  carries the ia block only (for JK → σ_it, σ_ta)
        #   ld_mo carries all blocks dressed by gm/opdm (for JK → σ_ia)
        l_mo = np.zeros((nmo, nmo), dtype=np.float64)
        l_mo[clsd, virt] = lia
        l_mo[virt, clsd] = lia.T
        ld_mo = np.zeros((nmo, nmo), dtype=np.float64)
        ld_mo[clsd, virt] = 2.0 * lia
        ld_mo[virt, clsd] = 2.0 * lia.T
        litm = lit @ gm
        ld_mo[clsd, acti] = litm
        ld_mo[acti, clsd] = litm.T
        ltam = opdm @ lta
        ld_mo[acti, virt] = ltam
        ld_mo[virt, acti] = ltam.T

        jmg, kmg = _jk_mo_from_trial_density_incremental(
            intw, mo_coeff, l_mo, jk_cache_l
        )
        jia, kia = _jk_mo_from_trial_density_incremental(
            intw, mo_coeff, ld_mo, jk_cache_ld
        )

        x_out = OrbitalStepBlocks.allocate(layout)
        sit, sia, sta = x_out
        sit_flat, sta_flat = sit.ravel(), sta.ravel()  # 1D aliases for 2D arrays

        # σ_it: closed–active
        sit += 2.0 * ((2.0 * jmg[clsd, acti] + kmg[clsd, acti]) @ gm)
        sit_flat += 2.0 * (components.mitju @ lit_flat)
        sit += lia @ components.mat
        sit_flat -= 2.0 * (components.mitua @ lta_flat)

        # σ_ia: closed–virtual
        sia += lit @ components.mat.T
        sia -= components.mij @ lia
        sia += lia @ components.mab.T
        sia += 2.0 * (2.0 * jia[clsd, virt] + kia[clsd, virt])
        sia += components.mit @ lta

        # σ_ta: active–virtual
        sta_flat -= 2.0 * (components.mitua.T @ lit_flat)
        sta += components.mit.T @ lia
        sta += 2.0 * (opdm @ (2.0 * jmg[acti, virt] + kmg[acti, virt]))
        sta_flat += 2.0 * (components.mtaub @ lta_flat)

        return x_out.x

    return _matvec


def _build_full_active_pair_jk_tensors(
    intw: IntWrapper,
    mo_coeff: NDArrayf64,
    mo: MOPartition,
    v_tumn: NDArrayf64,
    ktupq_cache: "KtupqCache",
) -> tuple[NDArrayf64, NDArrayf64]:
    nao, nmo = mo_coeff.shape
    n_closed, n_active = mo.n_closed, mo.n_active
    c_active = mo_coeff[:, n_closed : n_closed + n_active]
    v_tumn = v_tumn.reshape((n_active, n_active, nao, nao))

    v_tupq = np.empty((n_active, n_active, nmo, nmo), dtype=np.float64)
    c_active_prev, k_tupq = ktupq_cache.checkout(n_active, nao)
    d = np.empty((nao, nao), dtype=np.float64)
    k = np.empty((nao, nao), dtype=np.float64)

    for t in range(n_active):
        ct = c_active[:, t]
        for u in range(t, n_active):
            cu = c_active[:, u]
            np.multiply.outer(ct, cu, out=d)
            if c_active_prev is not None:
                d -= np.outer(c_active_prev[:, t], c_active_prev[:, u])

            j = v_tumn[t, u]
            v_tupq[t, u] = mo_coeff.T @ j @ mo_coeff

            k.fill(0.0)
            intw.k_fock(d, k, -1.0, symmetric_density=(t == u))
            k_tupq[t, u] += mo_coeff.T @ k @ mo_coeff

    # v_ut = v_tu, k_ut = k_tu^T
    ts, us = np.triu_indices(n_active, k=1)
    v_tupq[us, ts] = v_tupq[ts, us]
    k_tupq[us, ts] = k_tupq[ts, us].transpose(0, 2, 1)

    ktupq_cache.checkin(c_active, k_tupq)
    return v_tupq, k_tupq


def _build_gpq_from_full_tensors(
    v_tupq: NDArrayf64, k_tupq: NDArrayf64, opdm: NDArrayf64
) -> NDArrayf64:
    g = np.einsum("tupq,tu->pq", v_tupq, opdm, optimize=True)
    g += 0.5 * np.einsum("tupq,tu->pq", k_tupq, opdm, optimize=True)
    return g


def _build_mtupq(
    v_tupq: NDArrayf64,
    k_tupq: NDArrayf64,
    tpdm: NDArrayf64,
    n_active: int,
) -> NDArrayf64:
    a2 = n_active * n_active
    v_flat = v_tupq.reshape((a2, -1))
    k_flat = k_tupq.reshape((a2, -1))
    gijkl = tpdm.reshape((a2, a2))
    g4 = tpdm.reshape((n_active, n_active, n_active, n_active))

    mtupq = 2.0 * (gijkl @ v_flat)
    # galt[t,u,v,x] = g[t,v,u,x] + g[t,v,x,u]
    galt = (g4.transpose(0, 2, 1, 3) + g4.transpose(0, 3, 1, 2)).reshape(a2, a2)
    mtupq -= 2.0 * (galt @ k_flat)
    return mtupq.reshape(v_tupq.shape)


def _build_orbital_preconditioner_diag(
    mitju: NDArrayf64,
    mtaub: NDArrayf64,
    mij: NDArrayf64,
    mab: NDArrayf64,
    mo: MOPartition,
) -> NDArrayf64:
    n_closed, n_active, n_virtual = mo.n_closed, mo.n_active, mo.n_virtual
    npar = (n_closed * n_active) + (n_closed * n_virtual) + (n_active * n_virtual)
    out = np.zeros((npar,), dtype=np.float64)

    def _safe_recip(x: NDArrayf64) -> NDArrayf64:
        y = np.zeros_like(x)
        mask = np.abs(x) > 1.0e-30
        y[mask] = 1.0 / x[mask]
        return y

    it_vals = 2.0 * np.diagonal(mitju)
    ia_vals = (np.diagonal(mab)[None, :] - np.diagonal(mij)[:, None]).reshape((-1,))
    ta_vals = 2.0 * np.diagonal(mtaub)

    n_it = n_closed * n_active
    n_ia = n_closed * n_virtual
    out[:n_it] = _safe_recip(it_vals)
    out[n_it : n_it + n_ia] = _safe_recip(ia_vals)
    out[n_it + n_ia :] = _safe_recip(ta_vals)
    return out


def _jk_mo_from_trial_density_incremental(
    intw: IntWrapper,
    mo_coeff: NDArrayf64,
    l_mo: NDArrayf64,
    cache: "JKCache",
) -> tuple[NDArrayf64, NDArrayf64]:
    d_ao = mo_coeff @ l_mo @ mo_coeff.T

    den, j_ao, k_ao = cache.checkout(d_ao)
    intw.j_fock(den, j_ao, 1.0)
    intw.k_fock(den, k_ao, -1.0, symmetric_density=True)
    cache.checkin(d_ao, j_ao, k_ao)
    return mo_coeff.T @ j_ao @ mo_coeff, mo_coeff.T @ k_ao @ mo_coeff


@define
class KtupqCache:
    reset_interval: int
    call_count: int = 0
    ck: tuple[NDArrayf64, NDArrayf64] | None = None

    def checkout(self, n_active: int, nao: int) -> tuple[NDArrayf64 | None, NDArrayf64]:
        if self.call_count % self.reset_interval == 0:
            self.ck = None
        if self.ck is None:
            return None, np.zeros((n_active, n_active, nao, nao), dtype=np.float64)
        return self.ck

    def checkin(self, c_active: NDArrayf64, k_tupq: NDArrayf64):
        self.ck = (c_active, k_tupq)
        self.call_count += 1


@define
class JKCache:
    reset_interval: int
    call_count: int = 0
    djk: tuple[NDArrayf64, NDArrayf64, NDArrayf64] | None = None

    def checkout(self, d: NDArrayf64) -> tuple[NDArrayf64, NDArrayf64, NDArrayf64]:
        if self.call_count % self.reset_interval == 0:
            self.djk = None
        if self.djk is None:
            return d, np.zeros_like(d), np.zeros_like(d)
        d_prev, j, k = self.djk
        return d - d_prev, j, k

    def checkin(self, d: NDArrayf64, j: NDArrayf64, k: NDArrayf64):
        self.djk = (d, j, k)
        self.call_count += 1
