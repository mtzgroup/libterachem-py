"""CASCI, direct CI solver, adapted from TeraChem tests/CIBox/naphthalene_FP64"""

from terachem_util.ci import (
    cibox as _cibox,
    ActiveSpaceInfo,
    declare_cibox_options,
    declare_davidson_options,
    build_integrals,
)
from terachem_box import cibox
from terachem_box.types.cibox import CiSolveRequest
from terachem_util.integral import IntOptions, use_integral
from tc.scf.hf import RHFBuilder
from terachem_util.system import System
from terachem_util.linalg import diagonalize_fock
from terachem_util.context import use

import numpy as np

import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)


# naphthalene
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
nocc = mol.n_electrons // 2
active_space = ActiveSpaceInfo(
    # CASCI(10,10)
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


def load_density(c0_file):
    c0 = np.fromfile(c0_file, dtype=np.float64)
    c0 = c0.reshape((int(len(c0) ** 0.5), -1))
    c_occ = c0[:, :nocc]
    return 2.0 * c_occ @ c_occ.T


opts = IntOptions().double()
with use_integral(mol, basis, opts) as intw:
    hcore = intw.build_hcore()
    e_nuc = intw.nn_repulsion()
    _, x = intw.compute_overlap()
    den = load_density(Path(__file__).parent / "c0-naphthalene-rhf_631gss")

    fock, _ = RHFBuilder().build_fock(intw, den, hcore, return_energy=False)
    evals, c_mo = diagonalize_fock(fock, x)
    h_frz, e_core, v_tuvw = build_integrals(intw, active_space, c_mo, hcore, e_nuc)

    with use(_cibox(active_space, nmo=c_mo.shape[1], cibox_opt=cibox_opt)):
        cibox.load_hamiltonian(h_frz, v_tuvw)
        energies = np.empty(cibox_opt.num_states)
        ci_vecs = np.empty((cibox_opt.num_states, cibox.get_n_dets()))
        cibox.diagonalize_h_direct(
            CiSolveRequest.from_options(cibox_opt), ci_vecs, energies, evals, e_core
        )

print(f"Energies: {energies}")
ref = [-383.4182796069, -383.2146954343, -383.1970251452]
assert np.allclose(energies, ref, rtol=0, atol=1e-8)
