# Baseline notes — community SOTA `mamba-ssm` selective scan on Hygon BW1000 (DCU)

Role: **timed performance baseline** (speedup denominator) for the trusted
SelectiveScan task `tasks/selective_scan_bw1000_sota/`.  The correctness oracle
remains `reference.py` (CANNBench v2.1.1 golden), per HG-KDA
`references/performance-baseline.md`.

## 1. Choice and provenance

| item | value |
|---|---|
| package | `mamba-ssm==2.3.2.post1` (PyPI sdist) |
| upstream | https://github.com/state-spaces/mamba (Tri Dao / Albert Gu) |
| sdist | https://files.pythonhosted.org/packages/af/48/aa7bec0efc7453fa0512276c0069c854bf684219050294266534bfef34bb/mamba_ssm-2.3.2.post1.tar.gz |
| sdist sha256 | `104cc47e9101e5401a675fa2b784f2952b9b037f3b1dd83b5ac544394e95d028` |
| entry at timing | `mamba_ssm.ops.selective_scan_interface.selective_scan_fn` → `SelectiveScanFn.apply` → `selective_scan_cuda.fwd` |
| kernel | `csrc/selective_scan/selective_scan_fwd_kernel.cuh` |
| pinned importable layout | `/work/kda-ss/mamba-build/site-packages` inside container `kda-torchprof-bw1000` on `baai-bw1000` |
| built extension | `selective_scan_cuda.cpython-310-x86_64-linux-gnu.so`, sha256 `52aeb09fb47f25c4963b697142ffdf16965f4fa1336795ef09567cf5f795f312` |
| build log | `/work/kda-ss/mamba-build/build_guarded3.log`, sha256 `11d1f167f8dea7513f7de249a8b9148b790a46be44fc8b6157739ff838b840d9` |
| target device | Hygon BW1000, gfx936, 80 CUs, torch 2.9.0 / HIP 6.3.26045, DTK 26.04 (`hipcc` = dcc 25.10) |

Why this implementation: `mamba-ssm` is the upstream reference CUDA/HIP
implementation of the Mamba S6 selective scan (the operator's defining
implementation), maintained at the same repo as the Mamba paper; it ships a
fused C++/HIP kernel for the forward pass (`selective_scan_cuda.fwd`) including
the discretisation, scan, D skip and SiLU z gate.  It is the same community-SOTA
choice used by the parallel RTX 5090 task
(`tasks/selective_scan/task.json`, reference_kind `mamba_ssm_selective_scan`),
built here for Hygon BW1000 with a distinct series key
`dcu_mamba_ssm_selective_scan`.

## 2. Local build on Hygon BW1000 (DTK 26.04)

Build command (in container, from the unpacked sdist):

```bash
MAMBA_FORCE_BUILD=TRUE HIP_ARCHITECTURES=gfx936 MAX_JOBS=48 \
  /flagos/bin/python3 setup.py build_ext --inplace
```

Adaptations required to build and run correctly on this stack (all recorded
here; the upstream source is otherwise unmodified):

1. **ROCm version detection.**  `setup.py::get_hip_version()` parses
   `hipcc --version` for a line containing `HIP version`.  Hygon DTK `hipcc`
   prints `dcc version: 25.10.0-0` instead, so the parsed version is `None` and
   `setup.py` raises `TypeError: '<' not supported ...` at
   `if hip_version < Version("6.0")`.  Patch: when `get_hip_version()` returns
   `None`, fall back to `torch.version.hip` (`6.3.26045`).
2. **gflags/glog headers.**  The container's torch wheel was built with
   `C10_USE_GFLAGS` (`include/torch/headeronly/macros/cmake_macros.h`), but
   `/usr/include/gflags` is absent in the container, so compiling the C++ entry
   (`selective_scan_hip.cpp`, which includes `torch/python.h`) fails on
   `gflags/gflags.h`.  Headers/libs were copied from the host overlay into
   `/usr/local/{include,lib}`; no source change.
3. **hipify** (from the DTK `hipify` pip package in `setup.py`) generates
   `*_hip.cuh`/`*_hip.cpp` from the CUDA sources at build time.
4. **Guarded load/store in the forward kernel** (`kIsEvenLen=false`): the
   upstream vectorized even-length path (`kIsEvenLen = seqlen %
   (kNThreads*kNItems) == 0`, vector `BlockLoadVecT`/`BlockStoreVecT`) produces
   **non-deterministic wrong outputs** on this stack for `L % 2048 == 0`
   (i.e. when the kernel selects `kNThreads=128, kNItems=16`), including the
   official cases with `L=2048` and `L=4096`.  Evidence (HIP=4, fp32, seed 0):
   - `L=2047/2049/2560/4095/4097`: max abs error vs CPU golden ~6e-6..1e-5, 0
     elements > 0.05, repeated calls bit-identical.
   - `L=2048`: max abs error 0.35-0.40, 1656-1708 elements > 0.05, repeated-call
     max diff 0.36-0.46 (non-deterministic).
   - `L=4096`: max abs error 0.51-0.57, 3613-5555 elements > 0.05, repeated-call
     max diff 0.35-0.59.
   Forcing the guarded (scalar) load/store path (`kIsEvenLen=false`) makes all
   of them deterministic and accurate: `L=2048` max abs 5.5e-6 (fp32) /
   3.9e-3 (bf16, 1 ulp) / 4.9e-4 (fp16, 1 ulp), `L=4096` 7.1e-6 (fp32), repeat
   diff 0.  The guarded path is therefore the valid upstream configuration on
   this stack and is what the pinned baseline extension is built with.  The
   broken vectorized path is ~2x faster on large L (e.g. case 20 15.5 ms vs
   33.5 ms) but its output is wrong and non-deterministic, so it is not used
   as the benchmark denominator.

## 3. Adapter and full-call boundary

`baseline.py::selective_scan(u, delta, A, B_mat, C_mat, D_skip, z)` matches the
task contract `[B,L,D]` and maps to the upstream API:

- `u`, `delta`, `z`: `.transpose(1,2).contiguous()` → `[B,D,L]`
- `B_mat`, `C_mat`: `.transpose(1,2).contiguous()` → `[B,N,L]` (3D; the kernel
  expands to `[B,1,N,L]`, `n_groups=1`)
- `A`, `D_skip`: `.float()` (upstream requires fp32 weights)
- `delta_bias=None`, `delta_softplus=False`
- output: `.transpose(1,2).contiguous()` → `[B,L,D]` in `u.dtype`

Full-call boundary includes all layout transposes/casts + `selective_scan_fn`
forward (+ its SiLU z gate) + contiguous `[B,L,D]` output; no caching or
precomputed work.  Same freshly generated device inputs, same dtypes, same full
call boundary as the candidate.

## 4. Correctness of the baseline + measured speedups (starter = previous best)

Baseline vs CPU fp64 golden (all 20 official cases; `probe_baseline_result.json`):
max abs errors are at output-rounding level: bf16 3.9e-3 (1 ulp), fp16
9.8e-4 (1 ulp), fp32 1.5e-6..6.3e-6.  Baseline is deterministic (repeat diff 0
across all checked shapes).

Timing (HIP=4, interleaved 7-trial median, event full-call):
baseline 0.320 ms (case 1) .. 33.54 ms (case 20); starter (previous accepted
candidate `271b356a`, kernels_v4) 0.079..2.00 ms → geomean **11.84x** over 20
official cases.  (Under the *broken* vectorized path the baseline would be
~2x faster and the geomean would be ~6.2x — recorded only as an upper bound for
the invalid build, not used.)

## 5. Reproducing / checking the baseline

```bash
# inside container kda-torchprof-bw1000, device HIP=4
PYTHONPATH=/work/kda-ss/mamba-build/site-packages:/opt/flagtree \
  HIP_VISIBLE_DEVICES=4 DTK_VISIBLE_DEVICES=4 \
  /flagos/bin/python3 /work/kda-ss/sota-probe/probe_baseline.py
```

`baseline.py` verifies the extension `.so` sha256 at load; `eval.py` records
`baseline_provenance` in every `result.json`.
