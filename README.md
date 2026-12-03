
# libterachem.py

Electronic structure framework, powered by TeraChem.

### Get started

With uv:

```bash
uv add --index mtzgroup=https://mtzgroup.github.io/whl 'libterachem-py[cu12]'
```

With pip:

```bash
pip install --extra-index-url https://mtzgroup.github.io/whl 'libterachem-py[cu12]'
```

Pick the `cu12` or `cu13` runtime to match your CUDA driver.

> [!TIP]
> <details>
> <summary>If you have TeraChem installed locally, you could reuse it and drop the runtime dependency...</summary>
> You only need to install `libterachem-py` instead of `libterachem-py[cu*]`
> Then, make sure that
>
> - `${TeraChem}` is set, and
> - `${TeraChem}/lib` dir is in `${LD_LIBRARY_PATH}`
>
> These are usually set up if you have a TeraChem module loaded.
> </details>

Check out [usage examples](example/)!

### Development

See [`DEVELOPMENT.md`](DEVELOPMENT.md).
