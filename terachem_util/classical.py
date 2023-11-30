import numpy as np
from numpy.typing import NDArray
import scipy

from typing import Sequence


def nn_repulsion(coords: NDArray[np.float64], charges: Sequence[int]) -> float:
    u_idx = np.triu_indices(len(charges), k=1)
    dist = scipy.spatial.distance_matrix(coords, coords)
    zz = np.outer(charges, charges)
    return np.sum(zz[u_idx] / dist[u_idx])
