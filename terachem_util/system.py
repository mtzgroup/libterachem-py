from attrs import define
import numpy as np

from .units import Bohr
from .data import atomic_numbers
from .typing import NDArrayf64

from functools import cached_property
from pathlib import Path
from typing import Self


@define
class System:
    atm_names: list[str]
    geometry: NDArrayf64  # in Bohr

    @cached_property
    def charges(self) -> list[int]:
        return atomic_numbers[self.atm_names]

    @classmethod
    def from_str(cls, s: str, /, *, unit: str = "Angstrom") -> Self:
        fields = (line.split() for line in s.strip().splitlines())
        atmn, geom = zip(*((fd[0], [fd[1], fd[2], fd[3]]) for fd in fields))
        geom = np.array(geom, dtype=np.float64)
        if unit == "Angstrom":
            geom /= Bohr
        return cls(atm_names=atmn, geometry=geom)

    @classmethod
    def from_xyzfile(cls, fname: Path | str, /, *, unit: str = "Angstrom") -> Self:
        s = Path(fname).read_text().split("\n", 2)[2]
        return cls.from_str(s, unit=unit)
