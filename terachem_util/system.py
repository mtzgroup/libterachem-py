from attrs import frozen, evolve, field
import numpy as np

from .units import Bohr
from .data import atomic_numbers
from .typing import NDArrayf64

from functools import cached_property
from pathlib import Path
from typing import Self


@frozen
class System:
    atm_names: list[str]
    geometry: NDArrayf64  # in Bohr
    net_charge: int = 0
    multiplicity: int = 1

    @cached_property
    def charges(self) -> list[int]:
        return atomic_numbers[self.atm_names]

    @cached_property
    def n_electrons(self) -> int:
        return int(np.sum(self.charges) - self.net_charge)

    @cached_property
    def n_alpha_electrons(self) -> int:
        return (self.n_electrons + self.multiplicity - 1) // 2

    @cached_property
    def n_beta_electrons(self) -> int:
        return (self.n_electrons - self.multiplicity + 1) // 2

    @classmethod
    def from_str(cls, s: str, /, *, unit: str = "Angstrom") -> Self:
        lines = s.strip().splitlines()
        atm_names, geometry = _parse_geometry(lines, unit)
        return cls(atm_names=atm_names, geometry=geometry)

    @classmethod
    def from_xyzfile(cls, fname: Path | str, /, *, unit: str = "Angstrom") -> Self:
        s = Path(fname).read_text().split("\n", 2)[2]
        return cls.from_str(s, unit=unit)

    def with_(
        self, /, *, charge: int | None = None, spinmult: int | None = None
    ) -> Self:
        return evolve(
            self,
            **({"net_charge": charge} if charge is not None else {}),
            **({"multiplicity": spinmult} if spinmult is not None else {}),
        )


@frozen
class PeriodicSystem(System):
    # cell lengths in Bohr, angles in radians
    cell: list[float] = field(kw_only=True)

    @cached_property
    def lattice(self) -> NDArrayf64:
        a, b, c, alpha, beta, gamma = self.cell
        cx = c * np.cos(beta)
        cy = c * (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / np.sin(gamma)
        lattice = [
            [a, 0.0, 0.0],
            [b * np.cos(gamma), b * np.sin(gamma), 0.0],
            [cx, cy, np.sqrt(c * c - cx * cx - cy * cy)],
        ]
        return np.array(lattice)

    @classmethod
    def from_str(cls, s: str, /, *, unit: str = "Angstrom") -> Self:
        lines = s.strip().splitlines()
        cell_fields = lines[0].split()
        if cell_fields[0] != "3D":
            raise ValueError("PeriodicSystem requires '3D' prefix with cell parameters")
        cell = np.array(cell_fields[1:], dtype=np.float64)
        cell[3:] *= np.pi / 180.0  # angles: degrees -> radians
        if unit == "Angstrom":
            cell[:3] /= Bohr
        atm_names, geometry = _parse_geometry(lines[1:], unit)
        return cls(atm_names=atm_names, geometry=geometry, cell=cell.tolist())

    @classmethod
    def from_xyzfile(cls, fname: Path | str, /, *, unit: str = "Angstrom") -> Self:
        s = Path(fname).read_text().split("\n", 1)[1]
        return cls.from_str(s, unit=unit)


def _parse_geometry(lines: list[str], unit: str) -> tuple[list[str], NDArrayf64]:
    fields = (line.split() for line in lines)
    atmn, geom = zip(*((fd[0], [fd[1], fd[2], fd[3]]) for fd in fields))
    geom = np.array(geom, dtype=np.float64)
    if unit == "Angstrom":
        geom /= Bohr
    return list(atmn), geom
