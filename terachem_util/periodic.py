from terachem import periodicbox
from terachem.types.periodicbox import (
    LatticeVector,
    LatticeInfo,
    PeriodicParameter,
    PerioidicThreshold,
)
from .units import Bohr
from .typing import NDArrayf64

import numpy as np

from logging import getLogger

logger = getLogger(__name__)


# Ref: terachem/params.cpp
def setup_periodic_parameters(
    cell: list[float],
    shells_by_angmom: list[list[tuple[int, NDArrayf64, NDArrayf64]]],
    *,
    omega: float | None = None,
    orbital_cutoff: float = 1e-14,
    charge_cutoff_real: float = 1e-14,
    charge_cutoff_reciprocal: float = 1e-14,
) -> PeriodicParameter:
    lattice = setup_periodic_lattice(cell)
    # TODO: periodic fractional coordinates
    if omega is None:
        omega = periodicbox.get_optimized_omega(lattice.V_real)
        logger.info(f"Default periodic omega = {omega:.10f}")
    else:
        logger.info(f"Using user-defined omega = {omega:.10f}")
    # TODO: DFT uniform grid
    all_alphas = np.concatenate([c[1] for angl in shells_by_angmom for c in angl])

    return PeriodicParameter(
        omega=omega,
        min_primitive_exponent=np.min(all_alphas),
        max_primitive_exponent=np.max(all_alphas),
        lattice=lattice,
        thresholds=PerioidicThreshold(
            periodic_orbtial_cutoff=orbital_cutoff,
            periodic_charge_cutoff_real=charge_cutoff_real,
            periodic_charge_cutoff_reciprocal=charge_cutoff_reciprocal,
        ),
    )


def setup_periodic_lattice(cell: list[float]) -> LatticeInfo:
    lv = LatticeVector(
        real_space=np.empty(9),
        reciprocal_space=np.empty(9),
    )
    li = LatticeInfo(
        a=cell[0] / Bohr,
        b=cell[1] / Bohr,
        c=cell[2] / Bohr,
        alpha=cell[3] / 180.0 * np.pi,
        beta=cell[4] / 180.0 * np.pi,
        gamma=cell[5] / 180.0 * np.pi,
        unit_cell=lv,
        V_real=np.nan,
        K_min_norm=np.nan,
        dimension=3,
    )
    li.calculate_lattice_vector()
    li.print()
    return li
