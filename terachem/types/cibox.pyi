"""
Ref:
  - cibox/src/dcibox.h
"""

import numpy as np
from numpy.typing import NDArray

from dataclasses import dataclass

@dataclass
class ActiveSpaceInfo:
    num_active_orbitals: int
    num_closed_orbitals: int
    num_alpha_electrons: int
    num_beta_electrons: int

class DavidsonOptions:
    """Holds options for Davidson diagonalization"""

    num_states: int
    "Number of excited states to compute"
    num_guess_vecs: int
    "Number of guess vectors"
    guess_vecs_per_root: int
    "Number of guess vectors per root, used for direct CI"
    num_vecs_to_store: int
    "How much of the subspace should be saved"
    max_iter: int
    "Maximum number of iterations"
    max_subspace: int
    "Maximium number of trial vectors"
    collapse_vecs_per_root: int
    "Collapse to N vectors per root, used for direct CI"
    orthogonalization_rate: int
    "Orthogonalize and rebuild the subspace every N iterations"

    ctol: float
    "Convergence tolerance (CI coefficient residual)"
    stol: float
    "Tolerance for Davidson S matrix elements"

    user_guess: bool
    "Did the user supply a guess?"
    restart: bool
    "Do we create/read a restart file?"
    print_info: bool
    incremental: bool
    no_orth: bool
    rrfci: bool
    timings: int
    h00_block_size: int

    sigma_method: int
    "0: kh, 1: olsen"
    sigma_precision: int
    "0: double, 1: single, 2: mixed, 3: erisvd, 4: dynamic"

    spin_penalty: bool
    spin_penalty_value: float
    spin_project: bool
    spin_project_tol: float
    spin_project_method: int
    "0: gramschmidt, 1: inverseiter, 2: lowdin"
    follow_spin_expectation: bool
    casscfr_restart: bool
    max_product_terms: int
    preconditioner: int
    "0: diagonal, 1: orbenergy, 2: aveexchangeint"

    guess_file: str
    restart_file: str

    def set_defaults(self, n_states: int) -> None: ...
    def read_start_file(
        self,
        val: list[str],
        name: list[str],
        valid_rows: int,
        key_used: NDArray[np.int32],
        prefix: str,
    ) -> None: ...
    def sanity_check(self) -> None: ...

class CIBoxOptions:
    """Holds options for CIBox"""

    dav_opt: DavidsonOptions

    solver: int
    "Explicit (1) or direct (0)"

    target_states: NDArray[np.int32]
    num_singlets: int
    num_doublets: int
    num_triplets: int
    num_quartets: int
    num_quintets: int
    num_sextets: int
    num_septets: int

    # Variables for core-excited states
    num_core_singlets: int
    num_core_doublets: int
    num_core_triplets: int
    num_core_quartets: int
    num_core_quintets: int
    num_core_sextets: int
    num_core_septets: int
    cas_core: bool
    core_e_thres: float

    svd_thresh: float

    num_states: int

    grad_state: int
    grad_mult: int
    grad_print: bool

    num_alpha: int
    num_beta: int

    csf_basis: bool

    sigma_timings: int
    rdm_timings: int
    csf_timings: int
    list_timings: int

    paged_gpu_det_thresh: int

    rdm_unit_test: bool

    restart: bool
    restart_write_freq: int
    restart_file: str

    charges: bool
    ntos: bool
    enue: bool
    matrop_nos: bool
    relaxed_dipoles: bool
    dft: bool
    dft_embedding: bool
    spin_orbit: bool
    alpha_cas: bool
    alpha_cas_val: float
    save_vectors: bool
    write_vecs: bool
    overlaps: bool

    def set_defaults(self) -> None: ...
    def read_start_file(
        self,
        val: list[str],
        name: list[str],
        valid_rows: int,
        key_used: NDArray[np.int32],
        prefix: str,
    ) -> None: ...

class CiSolveRequest:
    """Per-solve description of which roots to compute."""

    target_states: NDArray[np.int32]
    core_states: NDArray[np.int32]
    num_states: int
    cas_core: bool
    core_e_thres: float
    restart: bool
    restart_file: str

    @staticmethod
    def from_options(opt: CIBoxOptions) -> CiSolveRequest: ...
