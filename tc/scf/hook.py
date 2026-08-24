from .util import Tabulator
from .protocol import SCFMethod, PreSCFData, SCFResult
from terachem_util.system import System
from terachem_util.integral import IntWrapper
from terachem_util.typing import NDArrayf64, FockLike

from attrs import define, Factory

from typing import Protocol, runtime_checkable, Any


class Ref[T]:
    def __init__(self, value: T):
        self.value = value


@runtime_checkable
class WithHookSCFGuess[FockT: FockLike](Protocol):
    def _hook_scf_guess(
        self,
        mol: System,
        basis: str,
        method: SCFMethod[FockT, Any],
        guess_ref: Ref[FockT | None],
    ) -> None: ...


@runtime_checkable
class WithHookSCFPrerun(Protocol):
    def _hook_scf_prerun(self, tab: Tabulator) -> None: ...


@runtime_checkable
class WithHookSCFPreloop(Protocol):
    def _hook_scf_preloop(
        self,
        intw: IntWrapper,
        pre: PreSCFData,
    ) -> None: ...


@runtime_checkable
class WithHookSCFPoststep(Protocol):
    def _hook_scf_poststep(
        self,
        r: SCFResult,
        tab: Tabulator,
    ) -> None: ...


@runtime_checkable
class WithHookSCFPostrun(Protocol):
    def _hook_scf_postrun(self, r_ref: Ref[SCFResult]) -> None: ...


@runtime_checkable
class WithHookGradientPostrun(Protocol):
    def _hook_gradient_postrun[FockT: FockLike](
        self,
        method: SCFMethod[FockT, Any],
        intw: IntWrapper,
        den: FockT,
        grad: NDArrayf64,
    ) -> None: ...


@define
class HookRegistry:
    _scf_guess: list[WithHookSCFGuess] = Factory(list)
    _scf_prerun: list[WithHookSCFPrerun] = Factory(list)
    _scf_preloop: list[WithHookSCFPreloop] = Factory(list)
    _scf_poststep: list[WithHookSCFPoststep] = Factory(list)
    _scf_postrun: list[WithHookSCFPostrun] = Factory(list)
    _gradient_postrun: list[WithHookGradientPostrun] = Factory(list)

    def register(self, hook: Any):
        if isinstance(hook, WithHookSCFGuess):
            self._scf_guess.append(hook)
        if isinstance(hook, WithHookSCFPrerun):
            self._scf_prerun.append(hook)
        if isinstance(hook, WithHookSCFPreloop):
            self._scf_preloop.append(hook)
        if isinstance(hook, WithHookSCFPoststep):
            self._scf_poststep.append(hook)
        if isinstance(hook, WithHookSCFPostrun):
            self._scf_postrun.append(hook)
        if isinstance(hook, WithHookGradientPostrun):
            self._gradient_postrun.append(hook)

    def hook_scf_guess[FockT: FockLike](
        self,
        mol: System,
        basis: str,
        method: SCFMethod[FockT, Any],
        guess_ref: Ref[FockT | None],
    ) -> None:
        for hook in self._scf_guess:
            hook._hook_scf_guess(mol, basis, method, guess_ref)

    def hook_scf_prerun(self, tab: Tabulator) -> None:
        for hook in self._scf_prerun:
            hook._hook_scf_prerun(tab)

    def hook_scf_preloop(
        self,
        intw: IntWrapper,
        pre: PreSCFData,
    ) -> None:
        for hook in self._scf_preloop:
            hook._hook_scf_preloop(intw, pre)

    def hook_scf_poststep(
        self,
        r: SCFResult,
        tab: Tabulator,
    ) -> None:
        for hook in self._scf_poststep:
            hook._hook_scf_poststep(r, tab)

    def hook_scf_postrun(self, r_ref: Ref[SCFResult]) -> None:
        for hook in self._scf_postrun:
            hook._hook_scf_postrun(r_ref)

    def hook_gradient_postrun[FockT: FockLike](
        self,
        method: SCFMethod[FockT, Any],
        intw: IntWrapper,
        den: FockT,
        grad: NDArrayf64,
    ) -> None:
        for hook in self._gradient_postrun:
            hook._hook_gradient_postrun(method, intw, den, grad)
