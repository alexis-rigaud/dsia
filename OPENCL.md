# Optional OpenCL training

Run the direct PyTorch exercise on the Intel UHD 620 with:

```bash
.venv/bin/python scripts/ex8_opencl.py
```

Or run the Keras exercise:

```bash
.venv/bin/python scripts/ex9_opencl.py
```

This uses the locally built [PyTorch/DLPrimitives OpenCL backend](https://github.com/artyom-beilis/pytorch_dlprim).
The host terminal must have access to the GPU; `clinfo -l` should list the UHD 620.
The Codex sandbox hides the GPU, so GPU verification requires host execution.

Each runner reuses its corresponding CPU exercise with `ocl:0` placement and
separate model/history filenames containing `opencl`. Ex8 retains 20 epochs.
Ex9 and its OpenCL runner share a maximum of 100 epochs and stop after ten
consecutive epochs without a lower validation loss, keeping the best checkpoint.
Ex9 metadata records the actual epoch count and the best epoch.
We initialize weights on CPU before moving them
to OpenCL because this backend lacks the generator interface used by Keras
initializers. Models saved in `.keras` format can be loaded on CPU.
Ex8 saves CPU tensors in its `.pt` checkpoint for portable reloads.
Some Keras operations fall back to CPU; see the measured results in
`reports/opencl_check.json`. CPU execution remains available through `ex9.py`.
Use the provided OpenCL entry points in a fresh Python process: importing the
CPU/audio modules first in an interactive session can load an older Conda C++
runtime and cause a `GLIBCXX_3.4.32` import error. The runners import the OpenCL
bridge before those modules; no system-library changes are required.

## Verified behavior and timing

On the UHD 620, PyTorch CNN inference matched the CPU reference within 1e-5
(observed maximum absolute difference 4.47e-08). Backpropagation produced finite
gradients and Adam updated weights. Keras completed two epochs over four real
training clips, validating on four other clips. Its best checkpoint reloaded on
CPU with matching validation metrics and also ran inference on OpenCL.

A limited Keras training benchmark used batches of 32 formed by repeating those
four training clips, four CPU threads, two warmup steps and five timed steps.
OpenCL timings explicitly synchronized the device. Median times were:

| Device | Seconds per batch |
| --- | ---: |
| CPU | 0.827 |
| UHD 620 via OpenCL | 3.725 |

OpenCL was about 4.5 times slower in this test. Observed CPU fallbacks were
`aten::var.correction`, `aten::rsqrt.out` and `aten::prod`; the extra transfers
add overhead. These timings do not establish full-epoch performance or isolate
the contribution of each fallback. No complete GPU dataset epoch or test-set
evaluation has run. The separate runner allows experimentation without changing
the CPU default.

A separate direct-PyTorch Ex8 check on 2026-12-15 measured:

| Device | Seconds per batch |
| --- | ---: |
| CPU | 0.619 |
| UHD 620 via OpenCL | 2.069 |

This test used batch size 32 from four repeated real training clips, four CPU
threads, two warmup steps and five synchronized timed steps. Timings include
batch transfers, forward/backward, Adam updates and loss/accuracy readout. OpenCL
was about 3.3 times slower in this test. Raw timings are in
`reports/ex8_opencl_check.json`; these and the earlier Keras timings are separate
measurements, not a simultaneous benchmark.

Ex8 completed two epochs over five real training and five validation clips,
including partial batches, and its GPU checkpoint reloaded on CPU with matching
validation metrics. Its CPU results matched the original CPU-only script
exactly in that short test. No complete GPU dataset epoch has run.

## Reproduce the native build

The current build uses PyTorch 2.6.0+cpu, Keras 3.16.0 and pybind11 2.13.6.
The existing `.venv` reuses the Conda environment's audio/PyTorch dependencies.
OpenCL headers, the ICD loader, a C++ compiler, CMake and Ninja must be installed.

These commands reproduce the source checkout from a fresh build directory:

```bash
.venv/bin/python -m pip install -r requirements-opencl.txt
git clone --recurse-submodules https://github.com/artyom-beilis/pytorch_dlprim.git build/_deps/pytorch_dlprim-src
git -C build/_deps/pytorch_dlprim-src checkout ae2d35eb09398cb22489b5b164475c6327e48e2b
git -C build/_deps/pytorch_dlprim-src submodule update --init --recursive
git -C build/_deps/pytorch_dlprim-src apply ../../../patches/pytorch-opencl-python-link.patch
```

The small Linux link patch removes an unnecessary `libpython` dependency that
otherwise loads an incompatible system Python library in this Conda setup.
The Windows Python-library link is retained.

Configure and build inside the repository's ignored `build/` directory:

```bash
.venv/bin/python - <<'PY'
import subprocess
import sys
import pybind11
import torch

subprocess.run([
    "cmake", "-S", "build/_deps/pytorch_dlprim-src", "-B", "build/opencl",
    "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
    f"-DPython3_EXECUTABLE={sys.executable}",
    f"-DPython3_ROOT_DIR={sys.base_prefix}",
    f"-DCMAKE_PREFIX_PATH={torch.utils.cmake_prefix_path}",
    f"-Dpybind11_DIR={pybind11.get_cmake_dir()}",
    "-DOCL_LIB=/usr/lib/x86_64-linux-gnu/libOpenCL.so",
    f"-DSQLITE3_PATH={sys.base_prefix}/include",
    f"-DSQLITE3_LIB={sys.base_prefix}/lib/libsqlite3.so",
], check=True)
PY
cmake --build build/opencl -j2
```

For subsequent rebuilds, reuse `cmake --build build/opencl -j2`.
