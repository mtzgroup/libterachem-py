from terachem_box import cibox
from terachem_util.typing import NDArrayf64

import numpy as np


def transition_opdm(
    n_active: int, ci_bra: NDArrayf64, ci_ket: NDArrayf64
) -> NDArrayf64:
    opdm = np.empty((n_active, n_active), dtype=np.float64)
    cibox.opdm_closed(opdm, ci_bra, ci_ket)
    return opdm


def transition_tpdm(
    n_active: int, ci_bra: NDArrayf64, ci_ket: NDArrayf64, t4: bool = False
) -> NDArrayf64:
    if t4:
        tpdm = np.empty((n_active, n_active, n_active, n_active), dtype=np.float64)
    else:
        tpdm = np.empty((n_active * n_active, n_active * n_active), dtype=np.float64)
    cibox.tpdm_closed(tpdm, ci_bra, ci_ket)
    return tpdm


def sigma(ci_vector: NDArrayf64) -> NDArrayf64:
    sigma = np.empty_like(ci_vector)
    cibox.get_sigma(ci_vector, sigma)
    return sigma


def hii_diagonal(mo_energy: NDArrayf64) -> NDArrayf64:
    n_dets = cibox.get_n_dets()
    hii = np.empty(n_dets, dtype=np.float64)
    cibox.get_hii(hii, mo_energy)
    return hii
