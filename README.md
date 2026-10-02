
# libterachem.py

Python bindings of the TeraChem library.
Check out [examples](example/) to see what it enables!

### Installation

Go to [the release page](https://github.com/mtzgroup/libterachem-py/releases) to download the wheel.
In a Python virtual environment,
```bash
pip install libterachem_py-*.whl
```

Make sure that
- `${TeraChem}` is set
- `${TeraChem}/lib` dir is in `${LD_LIBRARY_PATH}`

These are usually set up if you have a TeraChem module loaded.


### Development

#### Setup

```bash
cp .env.example .env
# edit .env to fill in the paths
```

We use `pixi` ([installation](https://pixi.prefix.dev/latest/installation/)) to manage the development environment.

```bash
pixi install
pixi run setup
```

#### Compilation

The build system is [meson-python](https://meson-python.readthedocs.io/).
It reads the TeraChem headers and boxes from `$TeraChem/{include,lib}` (a local TeraChem build, or a `libterachem-py-rt` build dir).
At configure time it runs the code generator (`gen`), which emits the nanobind sources into `src/` and the Python shims/stubs into `terachem_box/`.
Then it compiles `terachem_box/_core`.
The editable install rebuilds on import. Editing `meson.build` (e.g. adding a box), a TeraChem box header, or a `gen` template reconfigures automatically.
`pixi reinstall libterachem-py` is only needed when switching `$TeraChem` to a different tree.

For packaging, `pixi run wheel` produces a wheel in `dist/`.
To build the distributable `manylinux`, `abi3` wheel against a `libterachem-py-rt` build dir, run `./build.sh <rt-build-dir>` inside the `mtzgroup/libtcpy-rt-build` image (see [`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

#### `LibTeraChem.jl`

`pixi run meson compile -C <builddir> gen-jl` regenerates the Julia bindings into `$LIBTCJL_BASE` for the boxes without hand-written type bindings.

#### Adding support for a new Box

Add an entry to `box_specs` in [`meson.build`](meson.build) (name, function-name prefix, header).
If it carries hand-written type bindings, also add it to `type_boxes`.

#### Adding support for a new data type

Python side: `gen/util.py:TYPE_CPP2PY`

Extra type definitions go to `terachem_box/types/{box_name}.pyi`, and need to be registered in `gen/util.py:TYPE_EXTRA`.

C++ side: `gen/template_cpp.py:_args_transform`, with conversion wrappers defined in `src/util.hpp`

Extra type definitions go to `src/types/{box_name}.[hpp|cpp]`.