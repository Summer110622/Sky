![White clouds rising against a blue sky](docs/assets/sky-banner.png)

# Sky

Sky is a C++17 inference engine for Linux x86-64. Build the runtime once, then install only the kernels you need. CPU and CUDA kernels ship as separate plugins, so you can switch backends without rebuilding the runtime. Inference requires no Python.

The `apinfer` CLI runs the model and shows which plugin handled each operation. Both plugins support dense FP32 linear layers and ReLU.

## Install Sky

**[Download install.sh](https://summer110622.github.io/Sky/install.sh)** · [Installation guide](https://summer110622.github.io/Sky/) · [Review the script](install.sh)

On Linux x86-64, you’ll need Git, GNU Make, and a C++17 compiler.

```sh
curl -fsSLO https://summer110622.github.io/Sky/install.sh
sh install.sh cpu
```

If you downloaded the file in your browser, skip the first command. Choose `cuda` instead of `cpu` for NVIDIA GPUs, or `core` for the runtime alone. The installer reuses an existing `~/.local/bin/apinfer` and leaves your shell profile unchanged. Run `~/.local/bin/apinfer list` to see installed plugins.

## Build from source and run your first model on CPU

You’ll need GNU Make and a C++17 compiler. From the repository root, build the runtime and the CPU plugin:

```sh
make
make cpu-ref
export APINFER_PLUGINS="$PWD/build/installed"
build/apinfer install build/packages/cpu-ref
build/apinfer run examples/source-mlp --expect examples/source-mlp/expected.txt
```

Look for `plugin=cpu-ref` on all three nodes and `expect ok` at the end of the score check. The [example classifier](examples/source-mlp/README.md) runs `linear → relu → linear` on eight inputs and produces two scores per input. If any score falls outside the allowed tolerance, the command exits with an error.

## Run the same model on CUDA

You’ll need an NVIDIA GPU with a compatible driver and the CUDA Toolkit (`nvcc`) to build the plugin. You can start here without installing the CPU plugin. If you already built the runtime, `make cuda` is enough.

```sh
make core cuda
export APINFER_PLUGINS="$PWD/build/installed"
build/apinfer install build/packages/cuda
build/apinfer run examples/source-mlp --plugin cuda --expect examples/source-mlp/expected.txt
```

## Select and manage plugins

By default, Sky picks a compatible plugin for each operation in priority order. Use `--plugin` to require a specific backend. If that backend is unavailable, Sky reports the reason and exits without falling back.

```sh
build/apinfer list
build/apinfer doctor
build/apinfer run examples/source-mlp --plugin cpu-ref
build/apinfer remove cpu-ref
```

`doctor` checks plugin manifests and the environment. Use `run` to verify that a plugin can execute the model. To remove the CUDA plugin, run `build/apinfer remove cuda`.

Each package in `build/packages/<id>/` contains a `plugin.manifest` and a shared library (`.so`). **Install only plugins you trust.** They run in the same process and with the same permissions as `apinfer`.

## Tests and benchmarks

```sh
make check       # Core, CPU, legacy, and CUDA host-side checks; no GPU required
make test-cpu    # Install, run with automatic and explicit selection, then remove
make test-cuda   # Run the CUDA checks and the same lifecycle on an NVIDIA GPU
make test-both   # Verify the runtime's SHA-256 stays unchanged across both tests
```

`apinfer run MODEL --bench` reports the difference between a normal session (A) and calls through the plugin function table (B). Both paths use the function table, so A − B measures host overhead and excludes the cost of the table itself.

## Repository guide

| Path | Contents |
| --- | --- |
| [core/](core/) | CLI, model execution, and plugin management |
| [sdk/apinfer_plugin.h](sdk/apinfer_plugin.h) | Versioned C ABI and tensor interface for plugin authors |
| [plugins/cpu-ref/](plugins/cpu-ref/) | FP32 reference kernels in C++ |
| [plugins/cuda/](plugins/cuda/) | FP32 kernels in CUDA C++ |
| [tests/legacy/](tests/legacy/) | Regression tests for the original API |

## License

Sky is available under the [MIT License](LICENSE).
