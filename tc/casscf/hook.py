from tc.scf.util import Tabulator

from attrs import define, Factory

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class WithHookCASSCFPrerun(Protocol):
    def _hook_casscf_prerun(self, tab: Tabulator) -> None: ...


@define
class HookRegistry:
    _casscf_prerun: list[WithHookCASSCFPrerun] = Factory(list)

    def register(self, hook: Any) -> None:
        if isinstance(hook, WithHookCASSCFPrerun):
            self._casscf_prerun.append(hook)

    def hook_casscf_prerun(self, tab: Tabulator) -> None:
        for hook in self._casscf_prerun:
            hook._hook_casscf_prerun(tab)
