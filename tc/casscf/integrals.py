from .protocol import MOPartition
from terachem_util.ci import compute_h_frz_and_e_core
from terachem_util.integral import IntWrapper
from terachem_util.typing import NDArrayf64

from attrs import frozen
import numpy as np


@frozen
class CASSCFIntegrals:
    h_frz: NDArrayf64
    e_core: float
    v_tuvw: NDArrayf64
    v_tumn: NDArrayf64
    v_tumv: NDArrayf64


def build_casscf_integrals(
    intw: IntWrapper,
    mo: MOPartition,
    mo_coeff: NDArrayf64,
    hcore: NDArrayf64,
    e_nuc: float,
) -> CASSCFIntegrals:
    n_closed, n_active = mo.n_closed, mo.n_active
    h_frz, e_core = compute_h_frz_and_e_core(intw, mo_coeff, hcore, n_closed)
    e_core += e_nuc
    c_active = mo_coeff[:, n_closed : n_closed + n_active]
    v_tuvw, v_tumn, v_tumv = compute_v_tensors(intw, c_active)
    return CASSCFIntegrals(h_frz, e_core, v_tuvw, v_tumn, v_tumv)


def compute_v_tensors(
    intw: IntWrapper,
    c_active: NDArrayf64,
) -> tuple[NDArrayf64, NDArrayf64, NDArrayf64]:
    nao, n_active = c_active.shape
    v_tumn = np.zeros((n_active, n_active, nao, nao), dtype=np.float64)
    d = np.empty((nao, nao), dtype=np.float64)

    for t in range(n_active):
        ct = c_active[:, t]
        for u in range(t, n_active):
            cu = c_active[:, u]
            np.multiply.outer(ct, cu, out=d)
            intw.j_fock(d, v_tumn[t, u], 1.0)

    # v_ut = v_tu
    ts, us = np.triu_indices(n_active, k=1)
    v_tumn[us, ts] = v_tumn[ts, us]

    v_tumn = 0.5 * (v_tumn + v_tumn.transpose((0, 1, 3, 2)))
    v_tumv = np.einsum("tumn,nv->tumv", v_tumn, c_active, optimize=True)
    v_tuvw = np.einsum("mv,tumw->tuvw", c_active, v_tumv, optimize=True)
    v_tuvw = 0.5 * (v_tuvw + v_tuvw.transpose((2, 3, 0, 1)))

    return (
        v_tuvw.reshape((n_active * n_active, n_active * n_active)),
        v_tumn.reshape((n_active * n_active, nao * nao)),
        v_tumv.reshape((n_active * n_active, nao * n_active)),
    )
