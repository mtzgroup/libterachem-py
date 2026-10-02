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
    ZSolver: THCFitBoxZSolver
    PQ_inv_thre: float
    PQ_cholesky_eps: float
    AC_inv_thre: float
    GridPruneMode: THCFitBoxGridPruneMode
    GridPruneEps: float
    GridPruneDiagEps: float
    GridPruneCholeskyEps: float
    GridPruneCholeskyPanelSize: int
    GridPruneLocalCholeskyPreprune: int
    GridPruneLocalCholeskyMaxBlock: int
    GridPruneLocalCholeskyEps: float
    GridPruneIncludeAux: int
    FollowTHCBoxPointOrder: bool
    PrintLevel: int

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

class THCFitBoxZSolver(IntEnum):
    Z_SOLVER_AUTO = 0
    Z_SOLVER_PSEUDOINV = 1
    Z_SOLVER_CHOLESKY = 2
    Z_SOLVER_LU = 3
    Z_SOLVER_QR = 4
