# Installation

```bash
pip install sliced-transport
```

This installs PST with NumPy and SciPy, for Python 3.10 or newer. Check it:

```bash
python -c "import sliced_transport as st; print(st.__version__)"
```

The package is called `sliced-transport`, and the module you import is `sliced_transport`.

## With PyTorch or JAX

If PyTorch or JAX is already installed, there is nothing to do: pass a tensor or a JAX array and the result is of the
same kind.

They are not installed for you, since they are large and the right version depends on your GPU. For a GPU, install the
framework first with its own instructions ([PyTorch](https://pytorch.org/get-started/locally/),
[JAX](https://docs.jax.dev/en/latest/installation.html)). Nothing in PST is compiled, so it works with any build.

To get the default versions of both at the same time:

```bash
pip install "sliced-transport[all]"
```

PST loads PyTorch or JAX only when you pass its arrays, so having both installed is fine.

```{note}
If you use both on the same GPU in one program, set `XLA_PYTHON_CLIENT_PREALLOCATE=false` before JAX starts. By default
JAX reserves most of the GPU memory.
```

## Supported versions

| Dependency | Minimum | Notes |
|---|---|---|
| Python | 3.10 | 3.10 to 3.14 on Linux, 3.10 and 3.13 on macOS, 3.10, 3.13 and 3.14 on Windows |
| NumPy | 1.24 | installed with PST |
| SciPy | 1.10 | installed with PST |
| PyTorch | 2.1 | optional; CPU, NVIDIA GPU (CUDA), Apple GPU (MPS) |
| JAX | 0.4.27 | optional; CPU, NVIDIA GPU on Linux; float64 with `jax_enable_x64` |
| POT | 0.9.6 | tests only |

## Development install

```bash
git clone https://github.com/sliced-transport/python-sliced-transport.git
cd python-sliced-transport
pip install -e ".[dev]"          # tests (pytest, POT), docs and lint tools
pip install -e ".[all]"          # PyTorch and JAX
pytest
```

To take part, see [Contribute](contribute.md).

**Next**: the [quickstart](quickstart.md).
