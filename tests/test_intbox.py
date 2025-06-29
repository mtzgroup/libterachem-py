from terachem import intbox
from terachem_util import use
from terachem_util.basis import populate_basis_shells
from terachem_util.units import Bohr

import numpy as np


def test_overlap():
    atm_names = ["H", "H"]
    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.735]])
    pq_thre = 1e-15

    with use(intbox):
        bi = populate_basis_shells("sto-3g", atm_names)
        intbox.update_coors(pq_thre, coords / Bohr)
        s = np.empty((bi.nao_cart, bi.nao_cart))
        intbox.overlap(s)

    assert np.allclose(s, np.array([[1.0, 0.66315], [0.66315, 1.0]]))
