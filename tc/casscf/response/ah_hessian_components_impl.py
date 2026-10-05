from ..orbital_response import OrbitalStepBlocks, OrbitalStepLayout
from ..protocol import MOPartition
from ..regularization import safe_reciprocal
from .reference_intermediates import ReferenceStateIntermediates
from terachem_util.integral import IntWrapper
from terachem_util.typing import NDArrayf64, NDArrayInt

import numpy as np
from attrs import define, frozen
from scipy.linalg import lu_factor, lu_solve, solve_sylvester

from functools import cached_property
from typing import Callable


@frozen(slots=False)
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

    @cached_property
    def mitju_lu(self) -> tuple[NDArrayf64, NDArrayInt]:
        return lu_factor(2.0 * self.mitju)  # type: ignore

    @cached_property
    def mtaub_lu(self) -> tuple[NDArrayf64, NDArrayInt]:
        return lu_factor(2.0 * self.mtaub)  # type: ignore


def build_orbital_hessian_components(
    reference_state: ReferenceStateIntermediates,
    h_frz: NDArrayf64,
    mo: MOPartition,
) -> AHOrbitalHessianComponents:
    v_tupq = reference_state.v_tupq
    k_tupq = reference_state.k_tupq
    m_tupq = reference_state.m_tupq
    reference_terms = reference_state.reference_terms
    f_pq = reference_terms.g_pq + h_frz
    h_pi = reference_terms.h_pi
    j_pi = reference_terms.j_pi
    opdm = reference_terms.opdm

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

    mat = 4.0 * f_pq[virt, acti] - j_pi[virt, :] - h_pi[virt, :]
    mit = -2.0 * f_pq[acti, clsd].T - j_pi[clsd, :] - h_pi[clsd, :]
    mij = 4.0 * f_pq[clsd, clsd]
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

    V, K, M = v_tupq, k_tupq, m_tupq
    D = opdm
    Gamma = np.eye(na, dtype=np.float64) - D

    j_aa, h_aa = j_pi[acti, :], h_pi[acti, :]
    hg_aa = f_pq[acti, acti]
    jp_sym = j_aa.T + j_aa
    hp_sym = h_aa + h_aa.T
    mitju_shift = -0.5 * jp_sym + 2.0 * hg_aa - 0.5 * hp_sym
    mtaub_shift = -0.5 * jp_sym - 0.5 * hp_sym

    idx_a, idx_c, idx_v = np.arange(na), np.arange(nc), np.arange(nv)

    Kc, Vc, Mc = K[:, :, clsd, clsd], V[:, :, clsd, clsd], M[:, :, clsd, clsd]
    T1 = -4.0 * Kc + Kc.transpose(1, 0, 2, 3) - Vc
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

    Ka, Va, Ma = K[:, :, clsd, virt], V[:, :, clsd, virt], M[:, :, clsd, virt]
    T3 = 4.0 * Ka - Ka.transpose(1, 0, 2, 3) + Va.transpose(1, 0, 2, 3)
    _mtuia = (
        np.einsum("tu,ai->tuia", D, h_frz[virt, clsd])
        + Ma
        + np.einsum("uv,tvia->tuia", D, T3)
    )
    _mtuia[idx_a, idx_a] -= f_pq[virt, clsd].T
    mitua = _mtuia.transpose(2, 0, 1, 3).reshape(nc * na, na * nv)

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
    nc, na, nmo = mo.n_closed, mo.n_active, mo.nmo
    layout = OrbitalStepLayout.from_mo(mo)

    gm = (2.0 * np.eye(na, dtype=np.float64) - opdm) if na > 0 else np.zeros((0, 0))
    clsd, acti, virt = mo.space

    jk_cache_l, jk_cache_ld = jk_cache

    def _matvec(x: NDArrayf64) -> NDArrayf64:
        lit, lia, lta = OrbitalStepBlocks(x, layout)
        lit_flat, lta_flat = lit.ravel(), lta.ravel()

        l_upper = np.zeros((nmo, nmo), dtype=np.float64)
        l_upper[clsd, virt] = lia
        ld_upper = np.zeros((nmo, nmo), dtype=np.float64)
        ld_upper[clsd, virt] = 2.0 * lia
        ld_upper[clsd, acti] = lit @ gm
        ld_upper[acti, virt] = opdm @ lta

        jmg, kmg = _jk_mo_from_trial_density_incremental(
            intw, mo_coeff, l_upper, nc, jk_cache_l
        )
        jia, kia = _jk_mo_from_trial_density_incremental(
            intw, mo_coeff, ld_upper, nc + na, jk_cache_ld
        )

        x_out = OrbitalStepBlocks.allocate(layout)
        sit, sia, sta = x_out
        sit_flat, sta_flat = sit.ravel(), sta.ravel()

        sit += 2.0 * ((2.0 * jmg[clsd, acti] + kmg[clsd, acti]) @ gm)
        sit_flat += 2.0 * (components.mitju @ lit_flat)
        sit += lia @ components.mat
        sit_flat -= 2.0 * (components.mitua @ lta_flat)

        sia += lit @ components.mat.T
        sia -= components.mij @ lia
        sia += lia @ components.mab.T
        sia += 2.0 * (2.0 * jia[clsd, virt] + kia[clsd, virt])
        sia += components.mit @ lta

        sta_flat -= 2.0 * (components.mitua.T @ lit_flat)
        sta += components.mit.T @ lia
        sta += 2.0 * (opdm @ (2.0 * jmg[acti, virt] + kmg[acti, virt]))
        sta_flat += 2.0 * (components.mtaub @ lta_flat)

        return x_out.x

    return _matvec


def apply_orbital_block_preconditioner(
    x: NDArrayf64,
    layout: OrbitalStepLayout,
    components: AHOrbitalHessianComponents,
) -> NDArrayf64:
    blocks = OrbitalStepBlocks(x, layout)
    out = OrbitalStepBlocks.allocate(layout)

    it_flat = blocks.it.reshape((-1,))
    ta_flat = blocks.ta.reshape((-1,))
    out.it[...] = lu_solve(components.mitju_lu, it_flat).reshape(blocks.it.shape)
    out.ta[...] = lu_solve(components.mtaub_lu, ta_flat).reshape(blocks.ta.shape)
    out.ia[...] = _solve_sylvester_block(-components.mij, components.mab.T, blocks.ia)

    if not np.isfinite(out.x).all():
        return safe_reciprocal(components.preconditioner_diag, x)
    return out.x


def _build_orbital_preconditioner_diag(
    mitju: NDArrayf64,
    mtaub: NDArrayf64,
    mij: NDArrayf64,
    mab: NDArrayf64,
    mo: MOPartition,
) -> NDArrayf64:
    out = OrbitalStepBlocks.allocate(OrbitalStepLayout.from_mo(mo))
    out.it[...] = safe_reciprocal(2.0 * np.diagonal(mitju)).reshape(out.it.shape)
    out.ia[...] = safe_reciprocal(np.diagonal(mab)[None, :] - np.diagonal(mij)[:, None])
    out.ta[...] = safe_reciprocal(2.0 * np.diagonal(mtaub)).reshape(out.ta.shape)
    return out.x


def _jk_mo_from_trial_density_incremental(
    intw: IntWrapper,
    mo_coeff: NDArrayf64,
    u_mo: NDArrayf64,
    n_occ: int,
    cache: "JKCache",
) -> tuple[NDArrayf64, NDArrayf64]:
    d_ao = mo_coeff @ (u_mo + u_mo.T) @ mo_coeff.T
    den, j_ao, k_ao = cache.checkout(d_ao)
    intw.j_fock(den, j_ao, 1.0)
    if intw.k_fock_mo is None:
        # use incremental cache only for density K
        intw.k_fock(den, k_ao, -1.0, symmetric_density=True)
    else:
        # C (U + Uᵀ) Cᵀ = [C_o, W] [W, C_o]ᵀ with W = C U_oᵀ
        c_occ = mo_coeff[:, :n_occ]
        w = mo_coeff @ u_mo[:n_occ].T
        k_ao = np.zeros_like(d_ao)
        intw.k_fock_mo(np.hstack([c_occ, w]), np.hstack([w, c_occ]), k_ao, -1.0)
    cache.checkin(d_ao, j_ao, k_ao)
    return mo_coeff.T @ j_ao @ mo_coeff, mo_coeff.T @ k_ao @ mo_coeff


def _solve_linear_block(a: NDArrayf64, b: NDArrayf64) -> NDArrayf64:
    try:
        return np.linalg.solve(a, b)  # type: ignore
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(a, b, rcond=None)[0]  # type: ignore


def _solve_sylvester_block(a: NDArrayf64, b: NDArrayf64, c: NDArrayf64) -> NDArrayf64:
    try:
        return solve_sylvester(a, b, c)
    except np.linalg.LinAlgError:
        kron = np.kron(np.eye(a.shape[0], dtype=np.float64), b.T)
        kron += np.kron(a, np.eye(b.shape[0], dtype=np.float64))
        return _solve_linear_block(kron, c.reshape((-1,))).reshape(c.shape)  # type: ignore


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
