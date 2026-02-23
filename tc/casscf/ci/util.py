from .protocol import RootSpaces, SpinMultiplicity
from ..protocol import MOPartition
from terachem_util.ci import ActiveSpaceInfo
from terachem_util.system import System


def pack_active_space_info(mo: MOPartition, mol: System) -> ActiveSpaceInfo:
    return ActiveSpaceInfo(
        num_active_orbitals=mo.n_active,
        num_closed_orbitals=mo.n_closed,
        num_alpha_electrons=mol.n_alpha_electrons,
        num_beta_electrons=mol.n_beta_electrons,
    )


def root_spaces_converter(root_spaces: dict[SpinMultiplicity | int, int]) -> RootSpaces:
    return {SpinMultiplicity(mult): count for mult, count in root_spaces.items()}
