from tc.scf.hf import uhf
from tc.scf import SCF
from terachem_util.system import System

from attrs import evolve
import numpy as np

from collections import Counter
from contextlib import contextmanager
import logging

logging.basicConfig(level=logging.INFO)


mol = System.from_str("""
 O  0.0  0.0  0.0
 H  0.0  0.0  0.9697
""").with_(charge=0, spinmult=2)
calls = Counter()


def counted(op):
    """Layer that counts calls to one integral operation, delegating to the layer below."""

    # This implements terachem_util.integral.IntegralLayer
    @contextmanager
    def layer(intw):
        inner = getattr(intw, op)

        def wrapped(*args, **kwargs):
            calls[op] += 1
            return inner(*args, **kwargs)

        # Integrals is frozen, so overwrite the operation by creating a new instance.
        yield evolve(intw, **{op: wrapped})

    return layer


scf = SCF(
    mol,
    basis="def2-svp",
    method=uhf(),
    integral_layers=[counted("j_fock"), counted("k_fock")],
)

r = scf.run()
print(f"J/K builds: {dict(calls)}")
print(f"UHF energy: {r.energy:.10f}")
assert np.isclose(r.energy, -75.3263770130, rtol=0, atol=1e-8)
