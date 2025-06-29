
# libterachem.py

Python bindings of the TeraChem library.

### Installation

In a Python virtual environment (Python == 3.12),
```bash
pip install --extra-index-url http://fire-21-03.cluster:4090 libterachem-py
# yep, a makeshift internal PyPI server on Fire...
```

Make sure that
- `${TeraChem}` is set
- `${TeraChem}/lib` dir is in `${LD_LIBRARY_PATH}`

These are usually set up if you have a TeraChem module loaded.


### Development

```bash
conda env create --file environment.yml
conda activate libtcpy-dev
pre-commit install
make generate  # see Compilation
CXX=$(which icpx) bear -- make -j$(nproc)
```


#### Compilation

`make generate` takes `${TeraChem_src}` (default to `..`) as the TeraChem source directory.

```bash
# *box/src/*box.h -> .cpp .pyi
make generate
# .cpp -> .so
make -j$(nproc)
# .so .pyi -> .whl
make wheel
```


#### Adding support for a new Box

In `Makefile`, add a line under `generate` target:
```bash
python -m gen {box_name} {function_prefix}
```

In `src/lib.cpp`: add `#include "{box_name}.h"` and `bind_{box_name}(m);`

