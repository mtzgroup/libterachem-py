## Development

### Setup

We use `pixi` ([installation](https://pixi.prefix.dev/latest/installation/)) to manage the development environment.

```bash
cp .env.example .env
# edit .env to fill in the paths

pixi install
pixi run setup
```

### Compilation

The build system is [meson-python](https://meson-python.readthedocs.io/).
It reads the TeraChem headers and boxes from `$TeraChem/{include,lib}` (a local TeraChem build, or a `libterachem-py-rt` build dir).
At configure time it runs the code generator (`gen`), which emits the nanobind sources into `src/` and the Python shims/stubs into `terachem_box/`.
Then it compiles `terachem_box/_core`.
The editable install rebuilds on import. Editing `meson.build` (e.g. adding a box), a TeraChem box header, or a `gen` template reconfigures automatically.
`pixi reinstall libterachem-py` is only needed when switching `$TeraChem` to a different tree.

To build the distributable `manylinux`, `abi3` wheel against a `libterachem-py-rt` build dir, run `./build.sh <rt-build-dir>` inside the `mtzgroup/libtcpy-rt-build` image (see [`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

### Releasing

A release ships `libterachem-py` with the `libterachem-py-rt` wheels built from `libterachem-py-rt` `main` and TeraChem `develop`, all at matching versions:

1. Set that version in `meson.build`, in the `libterachem-py-rt-cu*` pins in `pyproject.toml`, and in `libterachem-py-rt`'s `meson.build`.
2. Tag and push, e.g.:

   ```bash
   git tag v2026.9.0
   git push origin main v2026.9.0
   ```

CI then builds, tests, pushes the tagged commit to the public mirror's `main`, attaches the wheels to the release on the mirror, and refreshes the [package index](https://github.com/mtzgroup/whl).

### `LibTeraChem.jl`

`pixi run meson compile -C <builddir> gen-jl` regenerates the Julia bindings into `$LIBTCJL_BASE` for the boxes without hand-written type bindings.

### Adding support for a new Box

Add an entry to `box_specs` in [`meson.build`](meson.build) (name, function-name prefix, header).
If it carries hand-written type bindings, also add it to `type_boxes`.

### Adding support for a new data type

Python side: `gen/util.py:TYPE_CPP2PY`

Extra type definitions go to `terachem_box/types/{box_name}.pyi`, and need to be registered in `gen/util.py:TYPE_EXTRA`.

C++ side: `gen/template_cpp.py:_args_transform`, with conversion wrappers defined in `src/util.hpp`

Extra type definitions go to `src/types/{box_name}.[hpp|cpp]`.

## Design overview

`tc` (method-level framework) is built from `terachem_util` (operation-level helpers), which wraps `terachem_box` (generated TeraChem bindings).
See [`example/`](example/README.md#develop-new-methods) for how to use and extend `terachem_util`.

For polymorphism, prefer interface (`Protocol`) and composition over inheritance. For smaller extensions, prefer multi-dispatch (`functools.singledispatch`) over less structural approaches (e.g. `if` branches).

### Integral wrappers are composable providers of operators

`Integrals` ([`terachem_util/integral/protocol.py`](terachem_util/integral/protocol.py)) is the interface for common operators (`j_fock`, `k_fock`, `xc_fock`, `*_grad`, ...). We construct integral context (context managers) with the following interfaces and utilities:
- An `IntegralBase` builds `Integrals` from a system and basis. `use_integral` is libterachem.py's `IntegralBase` implementation that covers molecular, periodic and ECP operations.
- An `IntegralLayer` maps `Integrals -> Integrals`, overwriting a subset of operations (e.g. `use_dft`, `use_thc_for(...)`).
- Compose one base and zero or more layers by stacking, e.g. `SCF(integral_layers=[...])`, `stack_layers`, `chained`.

TeraChem conventions:

- Matrices are in the Cartesian AO basis.
- Box state is generally a non-thread-safe singleton. We manage box state with context managers.

### Methods are composed from protocols

Key protocols for each method:

- SCF ([`tc/scf/protocol.py`](tc/scf/protocol.py))
  - `SCFMethod` (`FockBuilder` + `FockConverter`, e.g. `rhf()`, `rks(functional)`)
  - `SCFConverger` ([`tc/scf/converger/protocol.py`](tc/scf/converger/protocol.py))
  - `GuessFn`/`GuessIntFn`
- CASSCF
  - `CISolver` ([`tc/casscf/ci/protocol.py`](tc/casscf/ci/protocol.py))
  - `CASSCFConverger` ([`tc/casscf/converger/protocol.py`](tc/casscf/converger/protocol.py))
  - `OrbitalGuessFn` ([`tc/casscf/protocol.py`](tc/casscf/protocol.py))

### Hooks attach optional side effects to methods

Hooks extend a method for additional corrections or instrumentation by invoking callback functions at certain points during the method's execution.
`tc/*/hook.py` defines the hook protocols (`_hook_*`) for each method.
`__attrs_post_init__` of a method defines which objects passed to the method can register hooks.
A few examples of internal hook usage:
- `tc.qmmm.PointCharge` modifies Hcore in `_hook_scf_postcore`.
- `tc.scf.converger.diis.DIIS` registers "DIIS error" tabulator column in `_hook_scf_prerun`.
