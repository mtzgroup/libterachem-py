import numpy as np
import scipy

from typing import Sequence

from .typing import NDArrayf64


def nn_repulsion(coords: NDArrayf64, charges: Sequence[int]) -> float:
    u_idx = np.triu_indices(len(charges), k=1)
    dist = scipy.spatial.distance_matrix(coords, coords)
    zz = np.outer(charges, charges)
    return np.sum(zz[u_idx] / dist[u_idx])
