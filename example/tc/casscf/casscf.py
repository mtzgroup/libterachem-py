from tc.casscf import CASSCF, ActiveSpace
from tc.casscf.ci import DirectCI
from tc.casscf.gradient import StateSpecificTarget
from tc.scf.hf import rhf
from tc.scf import SCF
from terachem_util.system import System

import numpy as np

import logging

logging.basicConfig(level=logging.INFO)


# benzene
mol = System.from_str("""
 C  -0.8680387279   2.3308980288   0.0000000000
 C  -1.9992800986   1.4985612266   0.0000000000
 C   0.4184067779   1.7673826710   0.0000000000
 C   0.5736109152   0.3715305035   0.0000000000
 C  -0.5576304577  -0.4608062986   0.0000000000
 C  -1.8440759615   0.1027090598   0.0000000000
 H  -0.9889477052   3.4183114066   0.0000000000
 H  -3.0014621930   1.9375576868   0.0000000000
 H  -2.7253490877  -0.5457078732   0.0000000000
 H  -0.4367214767  -1.5482196759   0.0000000000
 H   1.2996799041   2.4157996058   0.0000000000
 H   1.5757930099  -0.0674659581   0.0000000000
""")
scf = SCF(mol, basis="6-31g", method=rhf())
cas = CASSCF(
    active_space=ActiveSpace(
        # CASSCF(6,6)
        num_active_orbitals=6,
        num_closed_orbitals=18,
        # active_orbitals are 1-based MO indices of the SCF reference (the 6 pi MOs)
        active_orbitals=(17, 20, 21, 22, 23, 30),
    ),
    # 7 singlet roots
    method=DirectCI(root_spaces={1: 7}),
)

with scf.session() as s, cas.session(s) as sc:
    r = sc.result
    assert r.converged
    print(f"State energies: {r.ci_result.state_energies}")
    print(f"SA-CASSCF energy: {r.energy:.10f}")

    # root index is 0-based over all states: 1 is the first excited singlet
    grad_s1 = sc.gradient(StateSpecificTarget(1))
    print(f"S1 gradient on C1: {grad_s1[0]}")
    # Without a target, the gradient of the state-averaged energy
    grad_sa = sc.gradient()
    print(f"SA gradient on C1: {grad_sa[0]}")

# fmt: off
ref = [-230.69378251, -230.51668184, -230.39837532, -230.39837532, -230.38427306, -230.33938305, -230.33938305]
# fmt: on
assert np.allclose(r.ci_result.state_energies, ref, rtol=0, atol=1e-6)
ref = [[0.0051246, -0.0460886, 0.0], [0.0047326, -0.0425638, 0.0]]
assert np.allclose([grad_s1[0], grad_sa[0]], ref, rtol=0, atol=1e-6)
