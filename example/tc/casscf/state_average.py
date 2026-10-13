from tc.casscf import CASSCF, ActiveSpace
from tc.casscf.ci import DirectCI
from tc.casscf.ci.state_average import FixedWeights
from tc.scf.hf import rhf
from tc.scf import SCF
from terachem_util.system import System

import numpy as np

import logging

logging.basicConfig(level=logging.INFO)


mol = System.from_str("""
 C   0.0000000000   0.0000000000   0.6695000000
 C   0.0000000000   0.0000000000  -0.6695000000
 H   0.0000000000   0.9289000000  -1.2321000000
 H   0.0000000000   0.9289000000   1.2321000000
 H   0.0000000000  -0.9289000000   1.2321000000
 H   0.0000000000  -0.9289000000  -1.2321000000
""")
scf = SCF(mol, basis="6-31gs", method=rhf())
cas = CASSCF(
    # Without active_orbitals, the MOs right after the closed shells are active (pi, pi*)
    active_space=ActiveSpace(num_active_orbitals=2, num_closed_orbitals=7),
    method=DirectCI(
        root_spaces={1: 2, 3: 1},
        # States are ordered by multiplicity, then energy: S0, S1, T1
        state_average=FixedWeights([0.5, 0.25, 0.25]),
    ),
)

with scf.session() as s:
    r = cas.run(s)
    assert r.converged

print(f"State energies (S0, S1, T1): {r.ci_result.state_energies}")
print(f"Weights: {r.ci_result.state_weights}")
print(f"SA-CASSCF energy: {r.energy:.10f}")
ref = [-78.05471717, -77.66325670, -77.89684498]
assert np.allclose(r.ci_result.state_energies, ref, rtol=0, atol=1e-6)
