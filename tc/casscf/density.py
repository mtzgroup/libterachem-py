from .protocol import MOPartition
from terachem_util.typing import NDArrayf64

import numpy as np


def symmetrize_opdm(opdm: NDArrayf64) -> NDArrayf64:
    return symmetrize_active_matrix(opdm)


def symmetrize_tpdm(tpdm: NDArrayf64) -> NDArrayf64:
    assert tpdm.ndim == 2, "TPDM must be a pair-density matrix"
    assert tpdm.shape[0] == tpdm.shape[1], "TPDM must be square"
    n2 = tpdm.shape[0]
    n_active = int(round(np.sqrt(n2)))
    assert n_active * n_active == n2, "TPDM dimensions must be a perfect square"
    g4 = tpdm.reshape((n_active, n_active, n_active, n_active))
    return symmetrize_active_pair_tensor(g4).reshape((n2, n2))


def symmetrize_active_matrix(x: NDArrayf64) -> NDArrayf64:
    return 0.5 * (x + x.T)


def symmetrize_active_pair_tensor(x: NDArrayf64) -> NDArrayf64:
    return 0.25 * (
        x
        + x.transpose((1, 0, 3, 2))
        + x.transpose((2, 3, 0, 1))
        + x.transpose((3, 2, 1, 0))
    )


def build_full_target_opdm(mo: MOPartition, active_opdm: NDArrayf64) -> NDArrayf64:
    out = np.zeros((mo.nmo, mo.nmo), dtype=np.float64)
    closed, active, _ = mo.space
    out[closed, closed] = 2.0 * np.eye(mo.n_closed, dtype=np.float64)
    out[active, active] = active_opdm
    return out


def embed_active_opdm(active_opdm: NDArrayf64, mo: MOPartition) -> NDArrayf64:
    out = np.zeros((mo.nmo, mo.nmo), dtype=np.float64)
    _, active, _ = mo.space
    out[active, active] = active_opdm
    return out
