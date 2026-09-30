from .util import Tabulator
from .protocol import SCFMethod, PreSCFData, SCFResult
from terachem_util.system import System
from terachem_util.integral import IntWrapper, IntegralBase
from terachem_util.basis import BasisSpec
from terachem_util.typing import NDArrayf64, FockLike

from attrs import define, Factory

from typing import Protocol, runtime_checkable, Any


class Ref[T]:
    def __init__(self, value: T):
        self.value = value


@runtime_checkable
class WithHookSCFPrepare(Protocol):
    def _hook_scf_prepare(
        self,
        mol: System,
        basis: BasisSpec,
        method: SCFMethod[Any, Any],
        integral_base: IntegralBase,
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
    _scf_prepare: list[WithHookSCFPrepare] = Factory(list)
    _scf_prerun: list[WithHookSCFPrerun] = Factory(list)
    _scf_preloop: list[WithHookSCFPreloop] = Factory(list)
    _scf_poststep: list[WithHookSCFPoststep] = Factory(list)
    _scf_postrun: list[WithHookSCFPostrun] = Factory(list)
    _gradient_postrun: list[WithHookGradientPostrun] = Factory(list)

    def register(self, hook: Any):
        if isinstance(hook, WithHookSCFPrepare):
            self._scf_prepare.append(hook)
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

    def hook_scf_prepare(
        self,
        mol: System,
        basis: BasisSpec,
        method: SCFMethod[Any, Any],
        integral_base: IntegralBase,
    ) -> None:
        for hook in self._scf_prepare:
            hook._hook_scf_prepare(mol, basis, method, integral_base)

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
