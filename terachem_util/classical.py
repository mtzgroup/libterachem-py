import numpy as np
import scipy

from typing import Sequence

from .typing import NDArrayf64


def nn_repulsion(coords: NDArrayf64, charges: Sequence[int | float]) -> float:
    charges_arr = np.asarray(charges, dtype=float)
    n_atoms = len(coords)
    if n_atoms < 2:
        return 0.0
    dist = scipy.spatial.distance.pdist(coords)
    i_idx, j_idx = np.triu_indices(n_atoms, k=1)
    pair_zz = charges_arr[i_idx] * charges_arr[j_idx]
    return float(np.sum(pair_zz / dist))


def nn_repulsion_grad(
    coords: NDArrayf64, charges: Sequence[int | float], grad: NDArrayf64
) -> None:
    charges_arr = np.asarray(charges, dtype=float)
    n_atoms = len(coords)
    if n_atoms < 2:
        return
    i_idx, j_idx = np.triu_indices(n_atoms, k=1)
    rij = coords[i_idx] - coords[j_idx]
    dist = np.linalg.norm(rij, axis=1)
    pair_zz = charges_arr[i_idx] * charges_arr[j_idx] / (dist**3)
    pair_vec = pair_zz[:, None] * rij
    np.add.at(grad, i_idx, -pair_vec)
    np.add.at(grad, j_idx, pair_vec)
