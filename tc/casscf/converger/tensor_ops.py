from terachem_util.typing import NDArrayf64

import numpy as np


def build_jpi(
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


def signed_floor(x: NDArrayf64, floor: float) -> NDArrayf64:
    mask_pos = x >= 0.0
    return np.where(mask_pos, np.maximum(x, floor), np.minimum(x, -floor))
