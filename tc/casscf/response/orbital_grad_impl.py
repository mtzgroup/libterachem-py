from ..orbital_response import (
    OrbitalStepBlocks,
    OrbitalStepLayout,
    build_step_from_antisymmetric_matrix,
)
from ..integrals import CASSCFIntegrals
from ..protocol import MOPartition
from .reference_intermediates import OrbitalDerivativeTerms, ReferenceStateIntermediates
from terachem_util.integral import IntWrapper
from terachem_util.typing import NDArrayf64

from attrs import frozen
import numpy as np


@frozen
class OrbitalGradient:
    g_pq: NDArrayf64
    g_pq_aux: NDArrayf64
    x_pq: NDArrayf64
    g: OrbitalStepBlocks
    b: OrbitalStepBlocks
    max_orbital_gradient: float


def build_orbital_gradient(
    intw: IntWrapper,
    mo_coeff: NDArrayf64,
    integrals: CASSCFIntegrals,
    mo: MOPartition,
    opdm: NDArrayf64,
    tpdm: NDArrayf64,
) -> OrbitalGradient:
    density_terms = OrbitalDerivativeTerms.build(
        intw, mo_coeff, integrals, mo, opdm, tpdm
    )
    return _build_orbital_gradient_impl(density_terms, integrals.h_frz, mo)


def build_orbital_gradient_cached(
    reference_state: ReferenceStateIntermediates,
    opdm: NDArrayf64,
    tpdm: NDArrayf64,
) -> OrbitalGradient:
    density_terms = reference_state.build_orbital_derivative_terms(opdm, tpdm)
    return _build_orbital_gradient_impl(
        density_terms, reference_state.integrals.h_frz, reference_state.mo
    )


def _build_orbital_gradient_impl(
    density_terms: OrbitalDerivativeTerms,
    h_frz: NDArrayf64,
    mo: MOPartition,
) -> OrbitalGradient:
    nmo = mo.nmo
    clsd, acti, virt = mo.space
    layout = OrbitalStepLayout.from_mo(mo)
    g_pq_aux = density_terms.g_pq
    hpi = density_terms.h_pi
    jpi = density_terms.j_pi

    x_pq = np.zeros((nmo, nmo), dtype=np.float64)
    if mo.n_active > 0:
        x_pq[:, clsd] += 2.0 * g_pq_aux[:, clsd]
        x_pq[:, acti] += hpi + jpi
    x_pq[:, clsd] += 2.0 * h_frz[:, clsd]

    g_pq = 2.0 * (x_pq - x_pq.T)
    max_orbital_gradient = float(np.max(np.abs(np.tril(g_pq, k=-1))))

    g = build_step_from_antisymmetric_matrix(g_pq, mo)

    h_g_diag = h_frz.diagonal() + g_pq_aux.diagonal()
    closed_diag = h_g_diag[clsd]
    active_diag = h_g_diag[acti]
    virtual_diag = h_g_diag[virt]
    opdm_diag = density_terms.opdm.diagonal()

    hpi_active_diag = hpi[acti, :].diagonal()
    jpi_active_diag = jpi[acti, :].diagonal()

    b = OrbitalStepBlocks.allocate(layout)
    b.ia[...] = 4.0 * (virtual_diag[None, :] - closed_diag[:, None])

    b.ta[...] = 2.0 * opdm_diag[:, None] * virtual_diag[None, :]
    b.ta[...] -= 2.0 * hpi_active_diag[:, None]
    b.ta[...] -= 2.0 * jpi_active_diag[:, None]

    b.it[...] = 4.0 * (active_diag[None, :] - closed_diag[:, None])
    b.it[...] += 2.0 * closed_diag[:, None] * opdm_diag[None, :]
    b.it[...] -= 2.0 * hpi_active_diag[None, :]
    b.it[...] -= 2.0 * jpi_active_diag[None, :]

    return OrbitalGradient(
        g_pq=g_pq,
        g_pq_aux=g_pq_aux,
        x_pq=x_pq,
        g=g,
        b=b,
        max_orbital_gradient=max_orbital_gradient,
    )
