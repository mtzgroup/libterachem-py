"""
Direct CI, adapted from tests/tests/CIBox/naphthalene_FP64
"""

from terachem import intbox, cibox
from terachem_util import use, gpubox
from terachem_util.ci import (
    cibox as _cibox,
    ActiveSpaceInfo,
    declare_cibox_options,
    declare_davidson_options,
    build_integrals,
)
from terachem_util.basis import populate_basis_shells
from terachem_util.classical import nn_repulsion
from terachem_util.system import System
from terachem_util.linalg import invsqrtm_spd

import numpy as np

import logging

logging.basicConfig(level=logging.INFO)


# Naphthalene
mol = System.from_str("""
 C   -2.433661   0.708302   0.000000
 C   -2.433661  -0.708302   0.000000
 H   -3.378045  -1.245972   0.000000
 H   -3.378045   1.245972   0.000000
 C   -1.244629   1.402481   0.000000
 C   -1.244629  -1.402481   0.000000
 C   -0.000077   0.717168   0.000000
 C   -0.000077  -0.717168   0.000000
 H   -1.242734   2.490258   0.000000
 H   -1.242734  -2.490258   0.000000
 C    1.244779   1.402533   0.000000
 C    1.244779  -1.402533   0.000000
 C    2.433606   0.708405   0.000000
 C    2.433606  -0.708405   0.000000
 H    1.242448   2.490302   0.000000
 H    1.242448  -2.490302   0.000000
 H    3.378224   1.245662   0.000000
 H    3.378224  -1.245662   0.000000
""")

basis = "6-31gss"
pq_thre = 1e-15
thresp, thredp = 0.0, 0.0  # double precision
active_space = ActiveSpaceInfo(
    num_active_orbitals=10,
    num_closed_orbitals=29,
    num_alpha_electrons=mol.n_alpha_electrons,
    num_beta_electrons=mol.n_beta_electrons,
)
with declare_cibox_options() as cibox_opt:
    cibox_opt.num_singlets = 3
with declare_davidson_options(cibox_opt) as dav_opt:
    dav_opt.ctol = 1e-4
    dav_opt.max_iter = 100
    dav_opt.sigma_precision = 0  # double precision
    # dav_opt.print_info = True


nocc = mol.n_electrons // 2
e_nuc = nn_repulsion(mol.geometry, mol.charges)


def load_c0_to_density(c0_file):
    c0 = np.fromfile(c0_file, dtype=np.float64)
    c0 = c0.reshape((int(len(c0) ** 0.5), -1))
    c_occ = c0[:, :nocc]
    return (c_occ @ c_occ.T) * 2


def fock2evcmo(fock, x):
    fockp = x @ fock @ x
    evals, cp = np.linalg.eigh(fockp)
    c = x @ cp
    return evals, c


with use(gpubox([0]), intbox):
    bi = populate_basis_shells(intbox, basis, mol.atm_names)
    intbox.update_coors(pq_thre, mol.geometry)

    hcore = np.zeros((bi.nao_cart, bi.nao_cart))
    intbox.one_e_k_core(hcore)
    xyzq = np.c_[mol.geometry, mol.charges]
    intbox.one_e_v_core(1.0, 0.0, 0.0, pq_thre, len(xyzq), xyzq, hcore)

    s = np.empty((bi.nao_cart, bi.nao_cart))
    intbox.overlap(s)
    x = invsqrtm_spd(s)
    den = load_c0_to_density("c0-naphthalene-rhf_631gss")

    fock = np.copy(hcore)
    intbox.j_fock_gen(thresp, thredp, 1.0, 0.0, 0.0, den, fock)
    intbox.k_fock_sym(thresp, thredp, -0.5, 0.0, 0.0, den, fock)

    evals, c_mo = fock2evcmo(fock, x)
    h_frz, e_core, v_tuvw = build_integrals(
        intbox, active_space, c_mo, hcore, e_nuc, thresp, thredp
    )

    with use(
        _cibox(
            active_space_info=active_space,
            o_energy=evals,
            nmo=c_mo.shape[1],
            cibox_opt=cibox_opt,
            e_core=e_core,
            h_frz=h_frz,
            v_tuvw=v_tuvw,
            use_davidson=True,
        )
    ):
        n_states = cibox_opt.num_states
        n_dets = cibox.get_n_dets()
        E = np.empty((n_states,), dtype=np.float64)
        Cvecs = np.empty((n_states, n_dets), dtype=np.float64)
        cibox.diagonalize_h_direct(Cvecs, E)
        print(f"Energy: {E}")
        assert np.allclose(
            E,
            [-383.41827967312111, -383.21469550523273, -383.19702521714089],
            atol=1e-8,
        )
