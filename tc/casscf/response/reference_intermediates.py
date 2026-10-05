from ..integrals import CASSCFIntegrals
from ..protocol import MOPartition
from terachem_util.integral import IntWrapper, k_fock_mo_density
from terachem_util.typing import NDArrayf64

import numpy as np
from attrs import define, frozen
from functools import cached_property
from typing import Self


@frozen
class OrbitalDerivativeTerms:
    opdm: NDArrayf64
    tpdm: NDArrayf64
    g_pq: NDArrayf64
    h_pi: NDArrayf64
    j_pi: NDArrayf64

    @classmethod
    def build(
        cls,
        intw: IntWrapper,
        mo_coeff: NDArrayf64,
        integrals: CASSCFIntegrals,
        mo: MOPartition,
        opdm: NDArrayf64,
        tpdm: NDArrayf64,
    ) -> Self:
        g_pq = _build_reference_g_pq_direct(intw, mo_coeff, integrals.v_tumn, mo, opdm)
        return cls._build_with_g_pq(mo_coeff, integrals, mo, opdm, tpdm, g_pq)

    @classmethod
    def _build_with_g_pq(
        cls,
        mo_coeff: NDArrayf64,
        integrals: CASSCFIntegrals,
        mo: MOPartition,
        opdm: NDArrayf64,
        tpdm: NDArrayf64,
        g_pq: NDArrayf64,
    ) -> Self:
        active = mo.space[1]
        return cls(
            opdm=opdm,
            tpdm=tpdm,
            g_pq=g_pq,
            h_pi=integrals.h_frz[:, active] @ opdm,
            j_pi=_build_jpi(mo_coeff, mo.n_active, tpdm, integrals.v_tumv),
        )


@define(slots=False)
class ReferenceStateIntermediates:
    mo_coeff: NDArrayf64
    integrals: CASSCFIntegrals
    mo: MOPartition
    reference_terms: OrbitalDerivativeTerms
    v_tupq: NDArrayf64
    k_tupq: NDArrayf64

    @cached_property
    def m_tupq(self) -> NDArrayf64:
        return _build_mtupq(
            self.v_tupq,
            self.k_tupq,
            self.reference_terms.tpdm,
            self.reference_terms.opdm.shape[0],
        )

    @classmethod
    def build(
        cls,
        intw: IntWrapper,
        mo_coeff: NDArrayf64,
        integrals: CASSCFIntegrals,
        mo: MOPartition,
        opdm: NDArrayf64,
        tpdm: NDArrayf64,
        ktupq_cache: "KtupqCache",
    ) -> Self:
        v_tupq, k_tupq = _build_full_active_pair_jk_tensors(
            intw, mo_coeff, integrals.v_tumn, mo, ktupq_cache
        )
        reference_terms = OrbitalDerivativeTerms.build(
            intw, mo_coeff, integrals, mo, opdm, tpdm
        )
        return cls(
            mo_coeff=mo_coeff,
            integrals=integrals,
            mo=mo,
            v_tupq=v_tupq,
            k_tupq=k_tupq,
            reference_terms=reference_terms,
        )

    def build_orbital_derivative_terms(
        self,
        opdm: NDArrayf64,
        tpdm: NDArrayf64,
    ) -> OrbitalDerivativeTerms:
        if opdm is self.reference_terms.opdm and tpdm is self.reference_terms.tpdm:
            return self.reference_terms
        g_pq = _contract_g_pq(self.v_tupq, self.k_tupq, opdm)
        return OrbitalDerivativeTerms._build_with_g_pq(
            self.mo_coeff, self.integrals, self.mo, opdm, tpdm, g_pq
        )


def _contract_g_pq(
    v_tupq: NDArrayf64,
    k_tupq: NDArrayf64,
    opdm: NDArrayf64,
) -> NDArrayf64:
    g_pq = np.einsum("tupq,tu->pq", v_tupq, opdm, optimize=True)
    g_pq += 0.5 * np.einsum("tupq,tu->pq", k_tupq, opdm, optimize=True)
    return g_pq


def _build_reference_g_pq_direct(
    intw: IntWrapper,
    mo_coeff: NDArrayf64,
    v_tumn: NDArrayf64,
    mo: MOPartition,
    opdm: NDArrayf64,
) -> NDArrayf64:
    nao = mo_coeff.shape[0]
    active = mo.space[1]
    exchange = np.zeros((nao, nao), dtype=np.float64)
    k_fock_mo_density(intw, opdm, mo_coeff[:, active], exchange, -1.0)

    gij_vec = opdm.reshape((mo.n_active * mo.n_active,))
    d_aux = exchange.reshape((nao * nao,)) + 2.0 * (v_tumn.T @ gij_vec)
    return 0.5 * (mo_coeff.T @ d_aux.reshape((nao, nao)) @ mo_coeff)


def _build_jpi(
    mo_coeff: NDArrayf64,
    n_active: int,
    tpdm: NDArrayf64,
    v_tumv: NDArrayf64,
) -> NDArrayf64:
    nao, _ = mo_coeff.shape
    v = v_tumv.reshape(n_active * n_active, nao, n_active)
    t = tpdm.reshape(n_active * n_active, n_active, n_active).transpose(0, 2, 1)
    # Contract over (ij, p)
    acc = np.tensordot(v, t, axes=([0, 2], [0, 1]))  # (nao, n_active)
    return 2.0 * (mo_coeff.T @ acc)


def _build_full_active_pair_jk_tensors(
    intw: IntWrapper,
    mo_coeff: NDArrayf64,
    v_tumn: NDArrayf64,
    mo: MOPartition,
    ktupq_cache: "KtupqCache",
) -> tuple[NDArrayf64, NDArrayf64]:
    nao, nmo = mo_coeff.shape
    n_closed, n_active = mo.n_closed, mo.n_active
    c_active = mo_coeff[:, n_closed : n_closed + n_active]
    v_tumn = v_tumn.reshape((n_active, n_active, nao, nao))

    v_tupq = np.empty((n_active, n_active, nmo, nmo), dtype=np.float64)
    k_fock_mo = intw.k_fock_mo
    if k_fock_mo is None:
        # use incremental cache only for density K
        c_active_prev, k_tupq = ktupq_cache.checkout(n_active, nmo)
    else:
        c_active_prev = None
        k_tupq = np.zeros((n_active, n_active, nmo, nmo), dtype=np.float64)
    d = np.empty((nao, nao), dtype=np.float64)
    k = np.empty((nao, nao), dtype=np.float64)

    for t in range(n_active):
        ct = c_active[:, t : t + 1]
        for u in range(t, n_active):
            cu = ct if u == t else c_active[:, u : u + 1]

            j = v_tumn[t, u]
            v_tupq[t, u] = mo_coeff.T @ j @ mo_coeff

            k.fill(0.0)
            if k_fock_mo is None:
                np.matmul(ct, cu.T, out=d)
                if c_active_prev is not None:
                    d -= np.outer(c_active_prev[:, t], c_active_prev[:, u])
                intw.k_fock(d, k, -1.0, symmetric_density=(t == u))
            else:
                k_fock_mo(ct, cu, k, -1.0)
            k_tupq[t, u] += mo_coeff.T @ k @ mo_coeff

    ts, us = np.triu_indices(n_active, k=1)
    v_tupq[us, ts] = v_tupq[ts, us]
    k_tupq[us, ts] = k_tupq[ts, us].transpose(0, 2, 1)

    if k_fock_mo is None:
        ktupq_cache.checkin(c_active, k_tupq)
    return v_tupq, k_tupq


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
    galt = (g4.transpose(0, 2, 1, 3) + g4.transpose(0, 3, 1, 2)).reshape(a2, a2)
    mtupq -= 2.0 * (galt @ k_flat)
    return mtupq.reshape(v_tupq.shape)


@define
class KtupqCache:
    reset_interval: int
    call_count: int = 0
    ck: tuple[NDArrayf64, NDArrayf64] | None = None

    def checkout(self, n_active: int, nmo: int) -> tuple[NDArrayf64 | None, NDArrayf64]:
        if self.call_count % self.reset_interval == 0:
            self.ck = None
        if self.ck is None:
            return None, np.zeros((n_active, n_active, nmo, nmo), dtype=np.float64)
        return self.ck

    def checkin(self, c_active: NDArrayf64, k_tupq: NDArrayf64):
        self.ck = (c_active, k_tupq)
        self.call_count += 1
