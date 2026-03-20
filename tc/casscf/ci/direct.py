from .state_average import FixedWeights, StateAverage
from .util import root_spaces_converter
from .protocol import (
    CIIntegrals,
    CIResult,
    CISolver,
    RootSpaces,
    SpinMultiplicity,
)
from terachem import cibox
from terachem.types.cibox import ActiveSpaceInfo, DavidsonOptions, CiSolveRequest
from terachem_util.context import use
from terachem_util.ci import (
    cibox as _cibox,
    declare_cibox_options,
    declare_davidson_options,
)
from terachem_util.typing import NDArrayf64

from attrs import Factory, define, field
import numpy as np

from typing import Callable


@define
class DirectCI(CISolver):
    root_spaces: RootSpaces = field(
        factory=lambda: {SpinMultiplicity.SINGLET: 1}, converter=root_spaces_converter
    )
    state_average: StateAverage = Factory(FixedWeights)
    set_davidson_options: Callable[[DavidsonOptions], None] = lambda _: None

    def solve(
        self,
        active_space_info: ActiveSpaceInfo,
        integrals: CIIntegrals,
        mo_energy: NDArrayf64,
    ) -> CIResult:
        assert len(mo_energy) == len(integrals.h_frz), "mo_energy/Hfrz shape mismatch"

        cibox_opt = _build_cibox_options(self.root_spaces, self.set_davidson_options)
        req = CiSolveRequest.from_options(cibox_opt)
        na = active_space_info.num_active_orbitals
        with use(_cibox(active_space_info, nmo=len(mo_energy), cibox_opt=cibox_opt)):
            cibox.load_hamiltonian(integrals.h_frz, integrals.v_tuvw)
            n_states = cibox_opt.num_states
            n_dets = cibox.get_n_dets()
            state_energies = np.empty((n_states,), dtype=np.float64)
            ci_vectors = np.empty((n_states, n_dets), dtype=np.float64)
            cibox.diagonalize_h_direct(
                req, ci_vectors, state_energies, mo_energy, integrals.e_core
            )
            state_weights = self.state_average.resolve(self.root_spaces, state_energies)
            opdm, tpdm = compute_state_averaged_rdms(na, ci_vectors, state_weights)

        sa_energy = float(np.dot(state_weights, state_energies))
        return CIResult(
            state_energies=state_energies,
            ci_vectors=ci_vectors,
            opdm=opdm,
            tpdm=tpdm,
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

    opdm = _symmetrize_opdm(opdm)
    tpdm = _symmetrize_tpdm(tpdm)
    return opdm, tpdm.reshape((n_active * n_active, n_active * n_active))


def _build_cibox_options(
    root_spaces: RootSpaces, dav_cb: Callable[[DavidsonOptions], None]
):
    with declare_cibox_options() as cibox_opt:
        for multiplicity, num_roots in root_spaces.items():
            label = multiplicity.name.lower()
            setattr(cibox_opt, f"num_{label}s", num_roots)
    with declare_davidson_options(cibox_opt) as dav_opt:
        dav_opt.max_iter = 100
        dav_cb(dav_opt)
    return cibox_opt


def _symmetrize_opdm(opdm: NDArrayf64) -> NDArrayf64:
    return 0.5 * (opdm + opdm.T)


def _symmetrize_tpdm(tpdm: NDArrayf64) -> NDArrayf64:
    return 0.25 * (
        tpdm
        + tpdm.transpose((1, 0, 3, 2))
        + tpdm.transpose((2, 3, 0, 1))
        + tpdm.transpose((3, 2, 1, 0))
    )
