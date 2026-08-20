from .protocol import RootSpaces, SpinMultiplicity
from .util import root_spaces_converter
from terachem_util.typing import NDArrayf64

from attrs import define, field
import numpy as np

from typing import Protocol

DEFAULT_DYNAMIC_WEIGHT_BANDWIDTH = 0.1102479816


class StateAverage(Protocol):
    def resolve(
        self,
        root_spaces: RootSpaces,
        state_energies: NDArrayf64,
    ) -> NDArrayf64: ...


def _weights_converter(x: NDArrayf64 | list[float] | None) -> NDArrayf64 | None:
    return np.asarray(x, dtype=np.float64) if x is not None else None


@define
class FixedWeights:
    weights: NDArrayf64 | None = field(converter=_weights_converter, default=None)

    def __attrs_post_init__(self) -> None:
        if self.weights is None:
            return
        assert np.all(self.weights >= 0.0), "state-average weights must be non-negative"
        weight_sum = np.sum(self.weights)
        assert weight_sum > 0.0, "sum(state-average weights) must be positive"
        self.weights /= weight_sum

    def resolve(
        self,
        root_spaces: RootSpaces,
        state_energies: NDArrayf64,
    ) -> NDArrayf64:
        n_states = len(state_energies)
        if self.weights is None:
            return np.full((n_states,), 1.0 / n_states, dtype=np.float64)
        return self.weights


@define
class DynamicWeights:
    highest_state_per_multiplicity: RootSpaces = field(converter=root_spaces_converter)
    bandwidth: float = DEFAULT_DYNAMIC_WEIGHT_BANDWIDTH

    def resolve(
        self,
        root_spaces: RootSpaces,
        state_energies: NDArrayf64,
    ) -> NDArrayf64:
        assert set(self.highest_state_per_multiplicity) == set(root_spaces), (
            "dynamic weights multiplicities and the root space multiplicities mismatch"
        )
        highest_energy = self._highest_energy_of_interest(root_spaces, state_energies)
        weights = self._calculate_weights(state_energies, highest_energy)
        return weights / np.sum(weights)

    def _highest_energy_of_interest(
        self, root_spaces: RootSpaces, state_energies: NDArrayf64
    ) -> float:
        highest_energy = float("-inf")
        offset = 0
        for multiplicity in SpinMultiplicity:
            if not (count := root_spaces.get(multiplicity, 0)):
                continue
            target = self.highest_state_per_multiplicity[multiplicity]
            assert target < count, (
                f"highest state of interest for {multiplicity.name.lower()}s must be "
                "less than the number of requested states"
            )
            highest_energy = max(highest_energy, float(state_energies[offset + target]))
            offset += count

        assert highest_energy != float("-inf")
        return highest_energy

    def _calculate_weights(
        self, state_energies: NDArrayf64, highest_energy: float
    ) -> NDArrayf64:
        energy_differences = state_energies - highest_energy
        weights = np.ones_like(state_energies)
        in_band = (energy_differences > 0.0) & (energy_differences < self.bandwidth)
        x = energy_differences[in_band] / self.bandwidth
        weights[in_band] = 1.0 - 3.0 * x * x + 2.0 * x * x * x
        weights[energy_differences >= self.bandwidth] = 0.0
        return weights
