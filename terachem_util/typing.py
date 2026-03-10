import numpy as np
from numpy.typing import NDArray

type NDArrayf64 = NDArray[np.float64]
type NDArrayi32 = NDArray[np.int32]
type NDArrayInt = NDArray[np.intp]

type NDArrayf64pair = tuple[NDArrayf64, NDArrayf64]
type FockLike = NDArrayf64 | NDArrayf64pair
