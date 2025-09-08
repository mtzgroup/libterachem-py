"""
Ref:
  - periodicbox/src/periodic_types.h
  - periodicbox/src/periodic_lattice_export.h
"""

import numpy as np
from numpy.typing import NDArray

from dataclasses import dataclass

@dataclass
class LatticeVector:
    r"""in au"""

    # R1.x, R1.y, R1.z, R2.x, R2.y, R2.z, R3.x, R3.y, R3.z
    real_space: NDArray[np.float64]
    # K1.x, K1.y, K1.z, K2.x, K2.y, K2.z, K3.x, K3.y, K3.z
    reciprocal_space: NDArray[np.float64]

@dataclass
class LatticeInfo:
    # in Bohr
    a: float
    # in Bohr
    b: float
    # in Bohr
    c: float
    # in radius
    alpha: float
    # in radius
    beta: float
    # in radius
    gamma: float
    unit_cell: LatticeVector
    # in Bohr^3
    V_real: float
    # in Bohr
    K_min_norm: float
    dimension: int

    def calculate_lattice_vector(self) -> None:
        pass

    def set_trash_default(self) -> None:
        pass

    def print(self) -> None:
        pass

@dataclass
class PerioidicThreshold:
    r"""
    Cutoff for periodic images (summation over \vec{R} \in R^3), has nothing to do with Schwartz bound
    """

    periodic_orbtial_cutoff: float
    periodic_charge_cutoff_real: float
    periodic_charge_cutoff_reciprocal: float

@dataclass
class PeriodicParameter:
    omega: float
    min_primitive_exponent: float
    max_primitive_exponent: float
    lattice: LatticeInfo
    thresholds: PerioidicThreshold
