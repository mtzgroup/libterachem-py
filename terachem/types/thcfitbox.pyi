"""
Ref:
  - thcfitbox/src/thcfitbox.h
"""

from enum import IntEnum

class THCFitBoxParams:
    def set_defaults(self) -> None: ...
    method: THCFitBoxMethod
    UseTiled3C: int
    UsePseudoInv: bool
    PQ_inv_thre: float
    AC_inv_thre: float
    GridPruneMode: THCFitBoxGridPruneMode
    GridPruneEps: float
    GridPruneDiagEps: float
    GridPruneCholeskyEps: float
    GridPruneIncludeAux: int
    FollowTHCBoxPointOrder: bool

class THCFitBoxMethod(IntEnum):
    PLAIN_LSAO_2C = 0
    PLAIN_LSAO_3C = 1
    PLAIN_LSAO_4C = 2

class THCFitBoxGridPruneMode(IntEnum):
    NONE = 0
    DIAG = 1
    CHOLESKY = 2
    DIAG_THEN_CHOLESKY = 3
    CHOLESKY_THEN_DIAG = 4
