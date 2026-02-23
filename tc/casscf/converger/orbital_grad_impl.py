from .orbital_step_impl import OrbitalStepBlocks, OrbitalStepLayout
from .tensor_ops import build_jpi
from ..integrals import CASSCFIntegrals
from ..protocol import MOPartition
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
    integrals: CASSCFIntegrals,
    mo: MOPartition,
    mo_coeff: NDArrayf64,
    opdm: NDArrayf64,
    tpdm: NDArrayf64,
) -> OrbitalGradient:
    nao, nmo = mo_coeff.shape
    n_active = mo.n_active
    clsd, acti, virt = mo.space
    layout = OrbitalStepLayout.from_mo(mo)

    c_active = mo_coeff[:, acti]
    d = c_active @ opdm @ c_active.T
    f = np.zeros((nao, nao), dtype=np.float64)
    # Match C++ BuildOrbGrad: exchange-only term here; Coulomb-like contribution
    # is added separately via Vtumn contraction below.
    intw.k_fock(d, f, -1.0, symmetric_density=True)

    gij_vec = opdm.reshape((n_active * n_active,))
    d_aux = f.reshape((nao * nao,)) + 2.0 * (integrals.v_tumn.T @ gij_vec)
    g_pq_aux = 0.5 * (mo_coeff.T @ d_aux.reshape((nao, nao)) @ mo_coeff)

    hpi = integrals.h_frz[:, acti] @ opdm
    jpi = build_jpi(mo_coeff, n_active, tpdm, integrals.v_tumv)

    x_pq = np.zeros((nmo, nmo), dtype=np.float64)
    if n_active > 0:
        x_pq[:, clsd] += 2.0 * g_pq_aux[:, clsd]
        x_pq[:, acti] += hpi + jpi
    x_pq[:, clsd] += 2.0 * integrals.h_frz[:, clsd]

    g_pq = 2.0 * (x_pq - x_pq.T)
    max_orbital_gradient = float(np.max(np.abs(np.tril(g_pq, k=-1))))

    g = OrbitalStepBlocks.allocate(layout)
    g.ia[...] = g_pq[virt, clsd].T
    g.ta[...] = g_pq[virt, acti].T
    g.it[...] = g_pq[acti, clsd].T

    h_g_diag = integrals.h_frz.diagonal() + g_pq_aux.diagonal()
    closed_diag = h_g_diag[clsd]
    active_diag = h_g_diag[acti]
    virtual_diag = h_g_diag[virt]
    opdm_diag = opdm.diagonal()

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
