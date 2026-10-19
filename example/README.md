Self-contained usage examples for

- [Run full calculations](#run-full-calculations) with the method framework (`tc`)
- [Develop new methods](#develop-new-methods) with the operation library (`terachem_util`, `terachem_box`)

For integration with external libraries (ASE, pyLibXC, cuEST, ...), see [`tcx` examples](https://github.com/mtzgroup/tcx/tree/main/example/README.md).

## Run full calculations

### SCF

- [`rhf.py`](tc/scf/rhf.py): Restricted Hartree-Fock, the minimal SCF calculation
- [`uhf_rohf.py`](tc/scf/uhf_rohf.py): Charge and spin multiplicity, UHF and ROHF
- [`dft.py`](tc/scf/dft.py): Kohn-Sham DFT with built-in and libXC functionals
- [`periodic.py`](tc/scf/periodic.py): Periodic Kohn-Sham DFT
- [`gradient.py`](tc/scf/gradient.py): Nuclear gradient
- [`guess.py`](tc/scf/guess.py): Initial guesses
- [`convergence.py`](tc/scf/convergence.py): Convergers, thresholds, and precision
- [`ecp.py`](tc/scf/ecp.py): Effective core potentials
- [`density_fitting.py`](tc/scf/density_fitting.py): Density fitting (RI-JK)
- [`thc.py`](tc/scf/thc.py): Tensor hypercontraction (THC) J/K, anchored at exact J/K of the guess

### CASSCF

- [`casscf.py`](tc/casscf/casscf.py): CASSCF from an RHF reference: active space, multiple roots, and nuclear gradients
- [`state_average.py`](tc/casscf/state_average.py): State averaging over several states and spins, with custom weights

### QM/MM

- [`point_charges.py`](tc/qmmm/point_charges.py): Electrostatic embedding in MM point charges, with QM and MM gradients

## Develop new methods

### Integrals

- [`rhf_fixpoint.py`](terachem_util/integral/rhf_fixpoint.py): Fixed-point RHF from integral primitives
- [`rks_fixpoint.py`](terachem_util/integral/rks_fixpoint.py): Fixed-point RKS from integral primitives
- [`rhf_gradient.py`](terachem_util/integral/rhf_gradient.py): Analytic RHF gradient from integral primitives
- [`custom_layer.py`](terachem_util/integral/custom_layer.py): Overwriting certain integral primitives by building a custom integral layer
- [`custom_functional.py`](terachem_util/integral/custom_functional.py): Writing an XC functional on the DFT grid integrator, then analyzing the density in real space

### Configuration interaction

- [`ci_direct.py`](terachem_util/ci/ci_direct.py): CASCI with direct CI solver

### Tensor hypercontraction

- [`custom_grid.py`](terachem_util/thc/custom_grid.py): THC factors on a user-supplied grid

### PySCF interoperability

- [`scf_jk.py`](terachem_util/pyscf/scf_jk.py): PySCF RHF with TeraChem J/K
- [`casscf_jk.py`](terachem_util/pyscf/casscf_jk.py): PySCF CASSCF with TeraChem J/K
