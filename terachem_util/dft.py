from terachem_box import dftbox

import numpy as np


type FunctionalSpec = tuple[str, float] | tuple[str, float, float]


def setup_functionals(*functionals: FunctionalSpec):
    """Set up functionals with weights and (optional) omegas for DFTBox."""
    fxnl, weights, params = [], [], []
    for fx, w, *p in functionals:
        fxnl.append(fx)
        weights.append(w)
        params.append(p[0] if p else np.nan)
    weights = np.array(weights, dtype=np.float64)
    params = np.array(params, dtype=np.float64)
    dftbox.init_functional(len(fxnl), fxnl, weights, params)


type LibxcSpec = tuple[int, float] | tuple[int, float, float, float]
"""(libxc_id, fraction) | (libxc_id, fraction, omega, beta)"""


def setup_functionals_libxc(
    *functionals: LibxcSpec,
    polarized: bool,
    contains_mgga: bool = False,
    pcm_epsilon: float = 0.0,
    pcm_alpha: float = 0.0,
) -> None:
    """Set up libXC functionals for DFTBox."""
    ids, fractions, omegas, betas = [], [], [], []
    for fid, frac, *rs in functionals:
        ids.append(fid)
        fractions.append(frac)
        omegas.append(rs[0] if rs else 0.0)
        betas.append(rs[1] if len(rs) > 1 else 0.0)
    dftbox.libxc_init_functional(
        len(ids),
        2 if polarized else 1,  # XC_UNPOLARIZED == 1, XC_POLARIZED == 2
        np.array(ids, dtype=np.int32),
        np.array(fractions, dtype=np.float64),
        np.array(omegas, dtype=np.float64),
        np.array(betas, dtype=np.float64),
        contains_mgga,
        pcm_epsilon,
        pcm_alpha,
    )
