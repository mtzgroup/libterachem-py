
# libterachem.py

Python bindings of the TeraChem library.
Check out [examples](example/) to see what it enables!

### Installation

Go to [the release page](https://github.com/mtzgroup/libterachem-py/releases) to download the wheel corresponding to your Python version.
In a Python virtual environment,
```bash
pip install libterachem_py-{VERSION_STRING}.whl
```

Make sure that
- `${TeraChem}` is set
- `${TeraChem}/lib` dir is in `${LD_LIBRARY_PATH}`

These are usually set up if you have a TeraChem module loaded.


### Development

#### Setup

Make sure that
- `${TeraChem_src}` (default to `..`) is pointing to the TeraChem source directory.

```bash
conda env create --file environment.yml
conda activate libtcpy-dev
pre-commit install
make generate
CXX=$(which icpx) bear -- make -j$(nproc)
```

#### Compilation

```bash
# *box/src/*box.h -> .cpp .pyi
make generate
# .cpp -> .so
make -j$(nproc)
# .so .pyi -> .whl
make wheel
# You can then pip install the wheel file produced in `dist/`
```

#### `LibTeraChem.jl`

Currently the code generator also generates the Julia bindings if `LIBTCJL_BASE` (default to `../LibTeraChem.jl`) exists.

#### Adding support for a new Box

In `Makefile`, add a line under `generate` target:
```bash
python -m gen box {box_name} {function_prefix}
```
Also, add appropriate libs to `LIBS`.

#### Adding support for a new data type

Python side: `gen/util.py:TYPE_CPP2PY`

Extra type definitions go to `terachem/types/{box_name}.pyi`, and need to be registered in `gen/util.py:TYPE_EXTRA`.

C++ side: `gen/template_cpp.py:_args_transform`, with conversion wrappers defined in `src/util.hpp`

Extra type definitions go to `src/types/{box_name}.[hpp|cpp]`.