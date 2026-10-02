from .state_average import FixedWeights, StateAverage
from .util import root_spaces_converter
from .protocol import CIIntegrals, CIResult, RootSpaces, SpinMultiplicity
from ..density import symmetrize_active_pair_tensor, symmetrize_opdm
from ..protocol import MOPartition
from terachem_box import cibox
from terachem_box.types.cibox import ActiveSpaceInfo, CIBoxOptions, CiSolveRequest
from terachem_util.ci import declare_cibox_options, declare_davidson_options
from terachem_util.context import use, cibox as _cibox
from terachem_util.typing import NDArrayf64

from attrs import Factory, define, field
import numpy as np

from contextlib import AbstractContextManager


@define
class DirectCI:
    root_spaces: RootSpaces = field(
        factory=lambda: {SpinMultiplicity.SINGLET: 1}, converter=root_spaces_converter
    )
    state_average: StateAverage = Factory(FixedWeights)
    _mo: MOPartition = field(init=False)
    _req: CiSolveRequest = field(init=False)

    def use(
        self, active_space_info: ActiveSpaceInfo, mo: MOPartition
    ) -> AbstractContextManager[None]:
        self._mo = mo
        opts = build_cibox_options(self.root_spaces)
        self._req = CiSolveRequest.from_options(opts)
        return use(_cibox(active_space_info, mo.nmo, opts))

    def solve(self, integrals: CIIntegrals, mo_energy: NDArrayf64) -> CIResult:
        cibox.load_hamiltonian(integrals.h_frz, integrals.v_tuvw)
        n_states = sum(self.root_spaces.values())
        n_dets = cibox.get_n_dets()
        state_energies = np.empty((n_states,), dtype=np.float64)
        ci_vectors = np.empty((n_states, n_dets), dtype=np.float64)
        cibox.diagonalize_h_direct(
            self._req, ci_vectors, state_energies, mo_energy, integrals.e_core
        )
        na = self._mo.n_active
        state_weights = self.state_average.resolve(self.root_spaces, state_energies)
        opdm, tpdm = compute_state_averaged_rdms(na, ci_vectors, state_weights)

        sa_energy = float(np.dot(state_weights, state_energies))
        return CIResult(
            state_energies=state_energies,
            ci_vectors=ci_vectors,
            opdm=opdm,
            tpdm=tpdm,
            state_weights=state_weights,
            sa_energy=sa_energy,
        )


def compute_state_averaged_rdms(
    n_active: int,
    ci_vectors: NDArrayf64,
    state_weights: NDArrayf64,
) -> tuple[NDArrayf64, NDArrayf64]:
    opdm = np.zeros((n_active, n_active), dtype=np.float64)
    tpdm = np.zeros((n_active, n_active, n_active, n_active), dtype=np.float64)
    opdm_tmp = np.empty_like(opdm)
    tpdm_tmp = np.empty_like(tpdm)

    for w, ci_vec in zip(state_weights, ci_vectors):
        if abs(w) <= 1.0e-15:
            continue
        opdm_tmp.fill(0.0)
        tpdm_tmp.fill(0.0)
        cibox.opdm_closed(opdm_tmp, ci_vec, ci_vec)
        cibox.tpdm_closed(tpdm_tmp, ci_vec, ci_vec)
        opdm += w * opdm_tmp
        tpdm += w * tpdm_tmp

    opdm = symmetrize_opdm(opdm)
    tpdm = symmetrize_active_pair_tensor(tpdm)
    return opdm, tpdm.reshape((n_active * n_active, n_active * n_active))


def build_cibox_options(root_spaces: RootSpaces) -> CIBoxOptions:
    with declare_cibox_options() as cibox_opt:
        for multiplicity, num_roots in root_spaces.items():
            label = multiplicity.name.lower()
            setattr(cibox_opt, f"num_{label}s", num_roots)
    with declare_davidson_options(cibox_opt) as dav_opt:
        dav_opt.max_iter = 100
        dav_opt.timings = 0
    return cibox_opt
