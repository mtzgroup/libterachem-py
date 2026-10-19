from .protocol import PreSCFData
from terachem_util.integral import IntWrapper, KParams
from terachem_util.typing import FockLike, NDArrayf64

import numpy as np


class AnchoredJK:
    """Anchors approximate J/K (e.g. THC) at the exact J/K on the guess density.

    Generalizes TeraChem `scf thcsadscf` (h + G_exact[D0] + G_approx[D - D0],
    for spin-averaged guess density D0). Instead of computing G_approx[D - D0]
    at every cycle, we compute C = G_exact[D0] - G_approx[D0] once at the
    beginning of SCF. C is added to Hcore, with energy correction -Tr(D0 C) / 2.

    Note that the first cycle reproduces the exact energy only when the guess
    itself is also spin-averaged (closed-shell, or SAD for open-shell).
    """

    def _hook_scf_postguess(
        self, intw: IntWrapper, pre: PreSCFData, guess: FockLike
    ) -> None:
        if intw.exact is None:
            raise ValueError(
                "AnchoredJK requires an approximate J/K layer over an exact J/K layer"
            )
        d0 = guess if isinstance(guess, np.ndarray) else guess[0] + guess[1]
        c = _jk_fock(intw.exact, d0, intw.k_params) - _jk_fock(intw, d0, intw.k_params)
        pre.hcore = pre.hcore + c
        pre.e_nuc -= 0.5 * float(np.vdot(d0, c))

    def _hook_gradient_postrun(self, method, intw, den, grad) -> None:
        raise NotImplementedError("AnchoredJK gradient is not implemented")


def _jk_fock(intw: IntWrapper, den: NDArrayf64, k: KParams) -> NDArrayf64:
    fock = np.zeros_like(den)
    intw.j_fock(den, fock)
    if k:
        intw.k_fock(den, fock, -0.5 * k.fr, -0.5 * k.lr, k.omega)
    return fock
