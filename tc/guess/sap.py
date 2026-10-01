from .hcore import _hcore_guess
from ..scf.protocol import SCFMethod, PreSCFData
from terachem_util.basis import load_basis
from terachem_util.integral import IntWrapper
from terachem_util.typing import FockLike, NDArrayf64

import numpy as np
from attrs import define

from typing import Any


@define
class SapGuess[FockT: FockLike]:
    """Superposition of atomic potentials, doi:10.1021/acs.jctc.8b01089."""

    sap_basis: str = "sap_grasp_large"

    def guess_int(
        self, intw: IntWrapper, pre: PreSCFData, method: SCFMethod[FockT, Any]
    ) -> FockT:
        vsap = sap_potential(intw, self.sap_basis)
        return _hcore_guess(pre.hcore + vsap, pre.x, method)


sap_guess = SapGuess()


def sap_potential(intw: IntWrapper, sap_basis: str) -> NDArrayf64:
    """Potential of the fitted atomic electron clouds screening the nuclei.

    Each element's single s shell lists normalized Gaussian charges (alpha, q)
    summing to -Z, whose potential is erf(sqrt(alpha) r) / r, doi:10.1063/5.0004046.
    """
    if intw.bi.has_ecp:
        raise NotImplementedError("SAP fits are all-electron, incompatible with ECPs")
    sap = load_basis(sap_basis, max_angmom=0)
    exps, xyzq = [], []
    for xyz, atm in zip(intw.system.geometry, intw.system.atm_names):
        ((_, (alpha, q)),) = sap[atm].shells
        exps.append(alpha)
        xyzq.append(np.c_[np.broadcast_to(xyz, (len(q), 3)), q])
    exps, xyzq = np.concatenate(exps), np.concatenate(xyzq)
    v = np.zeros((intw.bi.nao_cart, intw.bi.nao_cart))
    for alpha in np.unique(exps):
        intw.onee_v(xyzq[exps == alpha], v, 0.0, 1.0, np.sqrt(alpha))
    return v
