# cuDNN feasibility and NCU triage readiness — `special_xlogy_` on RTX 5090 (sm_120)

Research/probe report for task-3. Scope: `provenance/cudnn-ncu-analysis.md` only; all
NCU scratch artifacts and the test driver live under `/tmp` (outside the task dir).

## 0. Environment used for every probe

| item | value |
| --- | --- |
| device python | `/home/songpl/profiling-survey-experiments/NVIDIA-SOFTMAX-NSYS-NCU-20261106/.venv/bin/python` |
| torch | `2.14.1+cu130`, CUDA `13.0`, Triton `3.8.0` |
| cuDNN | runtime `torch.backends.cudnn.version() == 92400`; package `nvidia-cudnn-cu13 9.24.0.43`; headers `CUDNN_MAJOR 9 / MINOR 24 / PATCHLEVEL 0` |
| GPU | NVIDIA GeForce RTX 5090, compute capability `12.0`, 170 SMs, 33.63 GB, L2 `100663296` B (96 MiB), driver `580.196.07` |
| ncu (working) | `/usr/local/NVIDIA-Nsight-Compute-2026.3/ncu`, version `2026.3.1.0 (build 38829034)` |
| ncu (stale, fails) | `/usr/local/cuda-12.4/bin/ncu`, version `2024.1.0.0 (build 33681293)` |
| distribution root | `/home/songpl/.local/share/hgkda-kernel-design-web/distributions/0.9.1/894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f` (reported by `kda_doctor`) |
| task timing cases | 12 cases: `{float16,bfloat16,float32} x {1024, 65536, 1048576, 4096x4096}`; fp32 large is `special_xlogy_-timing-11`, fp32 small is `special_xlogy_-timing-8` |

The device python prints a harmless `nvidia_cutlass_dsl_packages.pth` traceback to
stderr on every startup (`ModuleNotFoundError: No module named 'nvidia_cutlass_dsl'`);
it does not affect imports, ncu CSV parsing, or `hgkda triage`. `pip` is not installed
in that venv, so installed distributions were enumerated with `importlib.metadata`.

---

## 1. cuDNN feasibility

### 1.1 Verdict

**`CUDNN_UNAVAILABLE`** — cuDNN 9.24 is installed and usable as a library, but it
exposes **no xlogy primitive and no Python/PyTorch binding**, and a multi-node
`LOG -> MUL -> compare/select` graph is not a fair full-call baseline for an in-place
`A.xlogy_(B)` call. The high-performance CUDA/cuDNN-class counterpart for this
memory-bound in-place elementwise op is the native ATen CUDA kernel
(`at::native::xlogy_kernel_cuda`); FlagGems is the second required baseline entry.
This matches the `CUDNN_UNAVAILABLE` entry already recorded in `baseline.py`.

### 1.2 Header evidence: no xlogy mode or API

Header root:
`/home/songpl/profiling-survey-experiments/NVIDIA-SOFTMAX-NSYS-NCU-20261106/.venv/lib/python3.10/site-packages/nvidia/cudnn/include`

`cudnn_graph.h` lines 544–610 define `cudnnPointwiseMode_t`. There are **51
`CUDNN_POINTWISE_*` enum entries** (52 textual occurrences, the extra being the
`CUDNN_POINTWISE_BINARY_SELECT` doc reference at line 1757), and **no
`CUDNN_POINTWISE_XLOGY`**:

| lines | modes |
| --- | --- |
| 546–554 | `ADD`(0) 546, `ADD_SQUARE`(5) 547, `DIV`(6) 548, `MAX`(3) 549, `MIN`(2) 550, `MOD`(7) 551, **`MUL`(1) 552**, `POW`(8) 553, `SUB`(9) 554 |
| 557–571 | `ABS`(10) 557, `CEIL`(11) 558, `COS`(12) 559, `EXP`(13) 560, `FLOOR`(14) 561, **`LOG`(15) 562**, `NEG`(16) 563, `RSQRT`(17) 564, `SIN`(18) 565, `SQRT`(4) 566, `TAN`(19) 567, `ERF`(20) 568, `IDENTITY`(21) 569, `RECIPROCAL`(22) 570, `ATAN2`(23) 571 |
| 574–581 | activations fwd: `RELU_FWD` 574, `TANH_FWD` 575, `SIGMOID_FWD` 576, `ELU_FWD` 577, `GELU_FWD` 578, `SOFTPLUS_FWD` 579, `SWISH_FWD` 580, `GELU_APPROX_TANH_FWD` 581 |
| 584–591 | activations bwd: `RELU_BWD` 584, `TANH_BWD` 585, `SIGMOID_BWD` 586, `ELU_BWD` 587, `GELU_BWD` 588, `SOFTPLUS_BWD` 589, `SWISH_BWD` 590, `GELU_APPROX_TANH_BWD` 591 |
| 594–599 | comparisons: **`CMP_EQ`(300) 594**, **`CMP_NEQ`(301) 595**, `CMP_GT` 596, `CMP_GE` 597, `CMP_LT` 598, `CMP_LE` 599 |
| 602–604 | `LOGICAL_AND` 602, `LOGICAL_OR` 603, `LOGICAL_NOT` 604 |
| 607 | `GEN_INDEX`(501) 607 |
| 609 | **`BINARY_SELECT`(601) 609** (ternary select: `y = predicate ? x : b`, three inputs) |
| 610 | `} cudnnPointwiseMode_t;` |

Commands and exact results:

```text
$ grep -rni 'xlogy\|xlog' <cudnn include dir>
NO MATCH in cudnn headers

$ grep -rl 'CUDNN_POINTWISE_' <cudnn include dir>
.../include/cudnn_graph.h
.../include/cudnn_graph_v9.h

$ for f in .../nvidia/cudnn/lib/libcudnn*.so.9; do nm -D "$f" | grep -i xlogy; done
(no output — no xlogy symbol exported by any cuDNN shared library)
```

So the only pointwise vocabulary cuDNN 9.24 offers is the 51 modes above; there is no
xlogy mode, no `cudnnXlogy` function, and no xlogy symbol in the binaries.

### 1.3 No Python cuDNN frontend/binding; no PyTorch cuDNN graph API

```text
$ <device python> -c 'import cudnn'
ModuleNotFoundError: No module named 'cudnn'

# importlib.util.find_spec: cudnn -> None, cudnn_frontend -> None,
#                           cudnn_frontend_python -> None
# importlib.metadata (77 distributions): only nvidia-cudnn-cu13 9.24.0.43;
#   no cudnn / cudnn-frontend / cudnn_frontend_python distribution.
# nvidia/cudnn/ contains only include/ and lib/ (no .py files).
```

`torch._C` cuDNN surface (no graph/frontend entry points):

```text
[x for x in dir(torch._C) if 'cudnn' in x.lower()] =
['_can_use_cudnn_attention', '_cuda_get_cudnn_benchmark_limit',
 '_cuda_set_cudnn_benchmark_limit', '_cudnn', '_cudnn_clear_dropout_state',
 '_cudnn_set_conv_benchmark_empty_cache', '_get_cudnn_allow_tf32',
 '_get_cudnn_batch_norm_reserve_space_size', '_get_cudnn_benchmark',
 '_get_cudnn_depthwise_kernel', '_get_cudnn_deterministic', '_get_cudnn_enabled',
 '_get_cudnn_sdp_enabled', '_has_cudnn', '_set_cudnn_allow_tf32',
 '_set_cudnn_benchmark', '_set_cudnn_depthwise_kernel', '_set_cudnn_deterministic',
 '_set_cudnn_enabled', '_set_sdp_use_cudnn']

torch._C._cudnn attrs = ['RNNMode', 'getCompileVersion', 'getRuntimeVersion',
                         'getVersionInt', 'is_cuda']
torch.backends.cudnn: is_available() == True, version() == 92400
```

The cuDNN graph backend is a **C/C++ descriptor API only**: pointwise ops are built
with `cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR, ...)`
(`cudnn_graph.h:1732`, enum at `1787`: `Y = op(alpha1*X) or Y = op(alpha1*X, alpha2*B)`),
tensor descriptors `CUDNN_ATTR_OPERATION_POINTWISE_{XDESC,BDESC,YDESC,TDESC}`
(`1740–1758`), and execution goes through
`cudnnBackendExecute(handle, executionPlan, variantPack)` (`cudnn_graph.h:3851`).
No Python binding exists for any of this.

### 1.4 `aten::xlogy_` does not dispatch to cuDNN

`torch.xlogy_` exists in torch 2.14.1 (`aten::xlogy_` overloads: `Tensor`,
`Scalar_Other`). Dispatch table dump:

```text
$ torch._C._dispatch_dump("aten::xlogy_.Tensor")
name: aten::xlogy_.Tensor
schema: aten::xlogy_.Tensor(Tensor(a!) self, Tensor other) -> Tensor(a!)
Functionalize:  .../RegisterFunctionalization_2.cpp:23715
ADInplaceOrView: .../ADInplaceOrViewType_0.cpp:5041
Tracer:         .../TraceType_6.cpp:8598
CPU:            .../RegisterCPU_2.cpp:3416
CUDA:           .../RegisterCUDA_0.cpp:13426
Meta:           .../torch/_meta_registrations.py:53
Autograd[alias]: .../VariableType_8.cpp:9839
CompositeExplicitAutogradNonFunctional[alias]: .../RegisterCompositeExplicitAutogradNonFunctional_0.cpp:6646
```

There is no `CUDNN` dispatch key at all in this build
(`torch._C._dispatch_has_kernel_for_dispatch_key("aten::xlogy_.Tensor", "CUDNN")`
raises `RuntimeError: could not parse dispatch key: CUDNN`).

`torch.profiler` on `A.xlogy_(B)` (fp32 4096x4096) shows the ATen CUDA kernel, not a
cuDNN kernel:

```text
void at::native::vectorized_elementwise_kernel<4,
  at::native::BinaryFunctor<float, float, float,
    at::native::xlogy_kernel_cuda(at::TensorIteratorBase&)::...::{lambda(float, float)#1}>,
  std::array<char*, 3ul>, false>(int, ...)
```

Torch semantics confirmed for the composition argument (from
`torch.special.xlogy.__doc__` and probes): `NaN` if `other` is `NaN`; `0` if `input`
is `0`; else `input * log(other)`. Probed values:
`xlogy(0,0)=0`, `xlogy(0,NaN)=NaN`, `xlogy(1,0)=-inf`, `xlogy(2,0)=-inf`,
`xlogy(0,2)=0`.

### 1.5 Can a cuDNN graph composition be a fair full-call baseline? No

To reproduce `xlogy(A, B)` with the available modes, a graph would need at least:

1. `LOG(B)` — `CUDNN_POINTWISE_LOG = 15` (`cudnn_graph.h:562`)
2. `MUL(A, logB)` — `CUDNN_POINTWISE_MUL = 1` (`cudnn_graph.h:552`)
3. `CMP_EQ(A, 0)` — `CUDNN_POINTWISE_CMP_EQ = 300` (`cudnn_graph.h:594`)
4. `CMP_NEQ(B, B)` to detect `other == NaN` — `CUDNN_POINTWISE_CMP_NEQ = 301`
   (`cudnn_graph.h:595`)
5. two `BINARY_SELECT` nodes — `CUDNN_POINTWISE_BINARY_SELECT = 601`
   (`cudnn_graph.h:609`): first select `NaN` when `B` is NaN, then select `0` when
   `A == 0`, else `A*log(B)`.

Node 4 is required for semantic parity: a single `where(A == 0, 0, A*log(B))` returns
`0` for `(A=0, B=NaN)`, while PyTorch returns `NaN`. So the composition is at least
5–6 pointwise nodes plus intermediate tensors, not a cuDNN xlogy primitive.

In-place contract mismatch: the pointwise operation descriptor has separate input
`X`/`B`/`T` and output `Y` tensor descriptors (`cudnn_graph.h:1740–1758`), i.e. it is
out-of-place. The only in-place facility in the graph API is for concat
(`CUDNN_ATTR_OPERATION_CONCAT_INPLACE_INDEX = 1802`, `cudnn_graph.h:922`; docs at
`2501`). Satisfying `xlogy_`'s in-place alias boundary (`out` aliases/mutates `A`)
would therefore require an out-of-place cuDNN graph run plus a copy-back kernel or
`cudaMemcpy` into `A` — extra work the native `A.xlogy_(B)` full call does not do.

Finally, there is no Python binding to build/run the graph: it would need a custom
C++/CUDA extension or ctypes calls into `libcudnn`, and it would still not be a
single-primitive vendor implementation. **Conclusion: not a fair full-call baseline;
record `CUDNN_UNAVAILABLE`.** The CUDA/cuDNN-class vendor baseline is the native ATen
CUDA `xlogy_kernel_cuda` entry, as pinned in `baseline.py` (`native_tensor`,
`native_torch`, `native_xlogy_out`, `native_special_xlogy_out`), with FlagGems
`special_xlogy_` as the second required entry.

---

## 2. NCU triage readiness

### 2.1 ncu version and RTX 5090 chip support

```text
$ /usr/local/NVIDIA-Nsight-Compute-2026.3/ncu --version
Version 2026.3.1.0 (build 38829034) (public-release)

$ /usr/local/NVIDIA-Nsight-Compute-2026.3/ncu --list-chips
ad102, ad103, ad104, ad106, ad107, ga100, ga102, ga103, ga104, ga106, ga107,
ga10b, gb100, gb102, gb10b, gb110, gb112, gb202, gb203, gb205, gb206, gb207,
gb20b, gb20c, gh100, gr100, tu102, tu104, tu106, tu116, tu117
```

`gb202` and `gb20b` (RTX 5090 / sm_120) are present in 2026.3. The stale
`/usr/local/cuda-12.4/bin/ncu` (2024.1.0) lists only ad/ga/gh/gv/tu chips (no
`gb202`/`gb20b`) and fails on this GPU:

```text
$ /usr/local/cuda-12.4/bin/ncu --target-processes all \
    --kernel-name regex:_xlogy_inplace_kernel --launch-count 1 \
    --metrics gpu__time_duration.sum --csv <device python> /tmp/xlogy_ncu_driver.py
==ERROR== Profiling is not supported on device 0. To find out supported GPUs refer --list-chips option.
(exit 1)
```

Always use `/usr/local/NVIDIA-Nsight-Compute-2026.3/ncu`.

### 2.2 Metric set

The skill helper (`.../skills/kernel-design/scripts/ncu_triage.py`, `METRICS` at
lines 26–43) requests 16 metrics:

```text
gpu__time_duration.sum
launch__waves_per_multiprocessor
launch__block_size
launch__grid_size
sm__warps_active.avg.pct_of_peak_sustained_active
sm__throughput.avg.pct_of_peak_sustained_elapsed
gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed
smsp__issue_active.avg.pct_of_peak_sustained_active
dram__throughput.avg.pct_of_peak_sustained_elapsed
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum
l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum
l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum
lts__t_sectors_op_read.sum
lts__t_sectors_op_write.sum
lts__t_sector_hit_rate.pct
smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct
```

**All 16 metrics collect successfully on RTX 5090 / sm_120** with ncu 2026.3 (verified
in `facts.json` for every capture below; no metric was N/A).

Note: the prior campaign's stage-1 capture
(`/home/songpl/orca/projects/kda/runs-rtx5090/hsb-20261229-stage1/workspace/probes/triage_capture.py`)
requested 18 metrics, adding `launch__registers_per_thread` and
`smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct`. Those two are useful
for Decision 5/6 (occupancy/register pressure, store coalescing) but are not in the
skill helper's set; the helper is sufficient for Decision 0–2 routing, and a fuller
capture can add them when memory-store mechanism evidence is needed.

### 2.3 Template one-call driver (in-place binary xlogy, two tensors A, B)

Written to `/tmp/xlogy_ncu_driver.py` (scratch, outside the task dir). The same code is
embedded here so it is reproducible even if `/tmp` is cleaned:

```python
#!/usr/bin/env python3
"""One-call Triton driver for Nsight Compute profiling of in-place xlogy.

The case is selected through environment variables because the skill helper
``ncu_triage.py`` launches the driver without extra argv:

  XLOGY_SHAPE   default "4096x4096"  (e.g. "1024", "65536", "1048576", "4096x4096")
  XLOGY_DTYPE   default "float32"    (float16 | bfloat16 | float32)
  XLOGY_WARMUP  default "0"          warmup launches on a small tensor (pitfall demo only)

The target kernel is launched exactly once at the end.  ncu profiles the first
matching launch; the skill helper passes no ``--launch-skip``, so a driver that
emits matching warmup launches would have its warmup profiled instead.  Keep
XLOGY_WARMUP=0 for helper captures; use a custom capture with ``--launch-skip``
if you need warmup launches.
"""
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _xlogy_inplace_kernel(a_ptr, b_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    # torch.special.xlogy: NaN if other is NaN; 0 if input == 0; else input*log(other)
    out = tl.where(b != b, float("nan"), tl.where(a == 0.0, 0.0, a * tl.log(b)))
    tl.store(a_ptr + offs, out.to(a_ptr.dtype.element_ty), mask=mask)


def _shape(text):
    return tuple(int(v) for v in text.replace("x", ",").split(",") if v)


def main():
    dtype_name = os.environ.get("XLOGY_DTYPE", "float32")
    dtype = getattr(torch, dtype_name)
    shape = _shape(os.environ.get("XLOGY_SHAPE", "4096x4096"))
    warmup = int(os.environ.get("XLOGY_WARMUP", "0"))

    torch.manual_seed(1740)
    a = torch.rand(shape, device="cuda", dtype=dtype) + 0.1
    b = torch.rand(shape, device="cuda", dtype=dtype) + 0.1
    n = a.numel()
    block = 1024
    grid = (triton.cdiv(n, block),)

    if warmup:
        wa = torch.rand((1024,), device="cuda", dtype=dtype) + 0.1
        wb = torch.rand((1024,), device="cuda", dtype=dtype) + 0.1
        wgrid = (triton.cdiv(1024, block),)
        for _ in range(warmup):
            _xlogy_inplace_kernel[wgrid](wa, wb, 1024, BLOCK=block)
        torch.cuda.synchronize()

    _xlogy_inplace_kernel[grid](a, b, n, BLOCK=block)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
```

Pattern properties (verified):

- Two tensors `A` and `B`; `A` is mutated in place, `B` is read-only — matches the
  `special_xlogy_` contract (`mutates: [A]`, `returns_alias_of: {out: A}`).
- Triton default `num_warps=4` with `BLOCK=1024` elements → `launch__block_size=128`
  threads; grid = `cdiv(numel, 1024)`: `4096x4096` → grid `16384`, `65536` → `64`,
  `1024` → `1`.
- Driver prints nothing to stdout, so ncu's `--csv` output stays clean for the
  helper's `parse_csv`.
- Kernel correctness checked against `torch.xlogy` on special values
  (`0/0`, `0/NaN`, `1/0`, `2/0`, `0/2`, `-1/2`) and on full 4096x4096 fp16/bf16/fp32
  inputs: exact match, `max abs diff = 0.0` for all three dtypes.
- For real candidate captures, replace the inline kernel with an import of
  `workspace/candidate.py` and set `--kernel regex:<candidate kernel name>`; keep the
  single-launch pattern (no matching warmup launches).

### 2.4 Exact working commands

Set once:

```bash
VENV=/home/songpl/profiling-survey-experiments/NVIDIA-SOFTMAX-NSYS-NCU-20261106/.venv
PY=$VENV/bin/python
SKILL=/home/songpl/.dsh/profiles/web/node_modules/hgkda-kernel-design/skills/kernel-design
DIST=/home/songpl/.local/share/hgkda-kernel-design-web/distributions/0.9.1/894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f
NCU=/usr/local/NVIDIA-Nsight-Compute-2026.3/ncu
```

Representative large case (fp32 4096x4096 = `special_xlogy_-timing-11`):

```bash
XLOGY_SHAPE=4096x4096 XLOGY_DTYPE=float32 $PY $SKILL/scripts/ncu_triage.py \
  --driver /tmp/xlogy_ncu_driver.py \
  --kernel regex:_xlogy_inplace_kernel \
  --python $PY \
  --ncu $NCU \
  --out /tmp/xlogy-ncu-probes/fp32-4096 \
  --distribution $DIST
```

Small cases (fp32 1024 = `timing-8`; fp32 65536 = `timing-9`):

```bash
XLOGY_SHAPE=1024  XLOGY_DTYPE=float32 $PY $SKILL/scripts/ncu_triage.py \
  --driver /tmp/xlogy_ncu_driver.py --kernel regex:_xlogy_inplace_kernel \
  --python $PY --ncu $NCU --out /tmp/xlogy-ncu-probes/fp32-1024 --distribution $DIST

XLOGY_SHAPE=65536 XLOGY_DTYPE=float32 $PY $SKILL/scripts/ncu_triage.py \
  --driver /tmp/xlogy_ncu_driver.py --kernel regex:_xlogy_inplace_kernel \
  --python $PY --ncu $NCU --out /tmp/xlogy-ncu-probes/fp32-65536 --distribution $DIST
```

Warmup-pitfall demonstration (`XLOGY_WARMUP=2`):

```bash
XLOGY_SHAPE=4096x4096 XLOGY_DTYPE=float32 XLOGY_WARMUP=2 $PY $SKILL/scripts/ncu_triage.py \
  --driver /tmp/xlogy_ncu_driver.py --kernel regex:_xlogy_inplace_kernel \
  --python $PY --ncu $NCU --out /tmp/xlogy-ncu-probes/fp32-4096-warmup2 --distribution $DIST
```

Workaround when warmup launches are unavoidable — direct ncu with `--launch-skip`:

```bash
XLOGY_SHAPE=4096x4096 XLOGY_DTYPE=float32 XLOGY_WARMUP=2 $NCU \
  --target-processes all --kernel-name regex:_xlogy_inplace_kernel \
  --launch-skip 2 --launch-count 1 \
  --clock-control none --cache-control none \
  --metrics gpu__time_duration.sum,launch__grid_size,launch__block_size \
  --csv $PY /tmp/xlogy_ncu_driver.py
```

Each helper run writes `ncu.csv`, `ncu.log`, `facts.json`, `triage.json` into `--out`.
The helper only runs `hgkda triage` when `--distribution` is supplied; the
`triage.json` output is a `hgkda.result/v1` wrapper whose `result` field is the
`hgkda.triage/v1` payload.

### 2.5 Observed captures and triage routing

All artifacts are under `/tmp/xlogy-ncu-probes/<case>/` (scratch; not in the task dir).

| capture | dtype / shape | grid / block | ncu ms | mem SOL % | SM SOL % | L2 hit % | plausible | triage |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `fp32-4096` | fp32 4096x4096 | 16384 / 128 | 0.1107 | 90.56 | 10.29 | 53.12 | true | **route / decision-5 (memory)** |
| `fp32-4096-r2` | fp32 4096x4096 | 16384 / 128 | 0.0964 | 88.82 | 11.63 | 47.96 | true | **route / decision-5 (memory)** |
| `fp16-4096` | fp16 4096x4096 | 16384 / 128 | 0.0236 | 83.20 | 53.59 | 89.18 | true | **route / decision-5 (memory)** |
| `fp32-1024` | fp32 1024 | 1 / 128 | 0.0016 | 13.15 | 0.04 | 106.82 | false | recollect / decision-0 (artifact, see pitfall 3) |
| `fp32-1024-r2` | fp32 1024 | 1 / 128 | 0.0017 | 13.36 | 0.04 | 89.67 | true | **route / decision-1 (small workload)** |
| `fp32-65536` | fp32 65536 | 64 / 128 | 0.0018 | 13.37 | 2.46 | 115.91 | false | recollect / decision-0 (artifact, see pitfall 3) |
| `fp32-65536-r2` | fp32 65536 | 64 / 128 | 0.0018 | 13.43 | 2.47 | 100.12 | true | **route / decision-1 (small workload)** |
| `fp32-65536-r3` | fp32 65536 | 64 / 128 | 0.0018 | 13.46 | 2.48 | 99.72 | true | **route / decision-1 (small workload)** |
| `fp32-4096-warmup2` | fp32 4096x4096 target, 2×1024 warmups | **1** / 128 | 0.0018 | 13.56 | 0.04 | 104.29 | true | route / decision-1 — **profiled the warmup, not the target** |

Representative `facts.json` for fp32 4096x4096 (first capture):

```json
{
  "backend": "nvidia",
  "duration": {"ncu": 0.1107},
  "flags": {"metrics_plausible": true, "release_build": true, "lineinfo": true},
  "metrics": {
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": 90.56,
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed": 90.56,
    "gpu__time_duration.sum": 0.110656,
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum": 262144.0,
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum": 4194304.0,
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum": 2071972.0,
    "launch__block_size": 128.0,
    "launch__grid_size": 16384.0,
    "launch__waves_per_multiprocessor": 8.03,
    "lts__t_sector_hit_rate.pct": 53.12,
    "lts__t_sectors_op_read.sum": 4194644.0,
    "lts__t_sectors_op_write.sum": 2098016.0,
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": 10.29,
    "sm__warps_active.avg.pct_of_peak_sustained_active": 84.26,
    "smsp__issue_active.avg.pct_of_peak_sustained_active": 13.64,
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct": 100.0
  }
}
```

`triage.json` for that capture (trimmed): `status: route`, `decision: decision-5`,
`classification: memory`, checks `compute SOL = 10.29`, `memory SOL = 90.56`, both
`passed: true`, `next_actions` = "fix coalescing and layout first", "widen or align
stores", ...; `missing: ["duration.ncu and duration.nsys"]` (non-blocking, see pitfall
6). For the small cases with plausible metrics, `triage.json` returns
`decision: decision-1` with findings `["grid does not fill all SMs at least once",
"achieved occupancy is below 60% without high compute/memory SOL"]`.

### 2.6 Pitfalls confirmed by these probes

1. **ncu version.** `/usr/local/cuda-12.4/bin/ncu` (2024.1.0) cannot profile RTX 5090
   (`==ERROR== Profiling is not supported on device 0`, exit 1); its `--list-chips`
   has no `gb202`/`gb20b`. Use `/usr/local/NVIDIA-Nsight-Compute-2026.3/ncu`.

2. **Warmup launch steals the capture.** The skill helper passes `--launch-count 1`
   but **no `--launch-skip`** (helper argparse lines 100–123), and ncu profiles the
   first launch matching `--kernel-name`. With `XLOGY_WARMUP=2`, the helper captured
   the tiny 1024-element warmup (`grid=1`, `0.0018 ms`) instead of the target
   4096x4096 launch (`grid=16384`, `0.1107 ms`). Use a **single-launch driver**
   (template above), or if warmups are required use a custom capture with
   `--launch-skip <N>` (verified: `--launch-skip 2` captured `grid=16384`,
   `0.0974 ms`). The prior campaign's `triage_capture.py` is such a custom wrapper.

3. **L2 hit-rate > 105% on tiny kernels trips the helper's plausibility guard.**
   The helper computes `plausible` as all `.pct`/`throughput` metrics in `0..105`
   (helper lines 139–141). `lts__t_sector_hit_rate.pct` is noisy on tiny launches and
   exceeded 105% (`106.82` for 1024, `115.91` for 65536); on identical repeats it was
   `89.67` and `99.72–100.12`. When it exceeds 105%, `facts.flags.metrics_plausible`
   becomes `false` and `hgkda triage` returns `recollect / decision-0` even though all
   counters were collected normally. This is a metric-noise artifact, not a failed
   collection. Workarounds: repeat the capture; or for tiny cases read the counters
   directly (`launch__waves_per_multiprocessor < 1`, `grid < 170` SMs →
   Decision-1); or use a custom capture that omits `lts__t_sector_hit_rate.pct` /
   sets flags appropriately. Do not treat `decision-0` on a tiny kernel as a real
   collection failure.

4. **Uncontrolled clocks and warm caches (`--clock-control none --cache-control none`).**
   - Duration varied ~13% across identical fp32 4096x4096 captures: `0.1107 ms`
     vs `0.0964 ms` (and `0.0974 ms` with `--launch-skip`), with memory SOL
     `90.56%` vs `88.82%`. Repeat captures or lock clocks for SOL-vs-roof work; keep
     settings identical when comparing candidates.
   - `--cache-control none` leaves inputs warm. RTX 5090 L2 is 96 MiB; fp16
     4096x4096 inputs (A+B = 67 MB) mostly fit in L2 → `lts__t_sector_hit_rate = 89.18%`,
     memory SOL `83.2%`, and SM/issue are high (`53.6%` / `82.2%`), whereas fp32
     4096x4096 inputs (134 MB) spill to DRAM → `53.12%` hit, `90.56%` DRAM SOL. For a
     pure DRAM roof comparison a flushed-cache capture (`--cache-control all`) is
     more representative, but never mix settings across candidates.

5. **Replay, not latency.** ncu's default `--replay-mode kernel` executes the selected
   launch multiple times to collect all metric passes. ncu durations and SOL
   percentages are diagnostic only; the formal full-call latency comes from the
   harness. Keep the driver at one target launch and do not treat post-launch tensor
   contents as a correctness oracle in this flow (correctness comes from the
   evaluator).

6. **`--nsys-ms` / Decision 0.** Omitting `--nsys-ms` leaves
   `"duration.ncu and duration.nsys"` in `triage.json` `missing`, but routing still
   proceeds (verified). For Decision 0's ratio check, measure the same full call with
   nsys (or `torch.profiler`) and pass `--nsys-ms`; for tiny host-bound cases the
   reference recommends nsys/`torch.profiler` instead of ncu. `nsys` is available at
   `/usr/local/cuda-12.4/bin/nsys` (2023.4.4), though it is old; `torch.profiler` is
   an alternative.

7. **CSV preamble / `.pth` noise.** ncu emits `==WARNING==`/`==PROF==` lines before
   the CSV header and the device python emits the `nvidia_cutlass_dsl` `.pth`
   traceback on stderr; the helper's `parse_csv` searches for the `"Metric Name"`
   header row, so both are tolerated. `ncu.log` contains the mixed text; `ncu.csv`
   contains stdout only.

8. **`--distribution` is required for routing.** Without it the helper still writes
   `facts.json` but skips `hgkda triage` and does not write `triage.json`. Use the
   distribution root from `kda_doctor` (above). Note: `kda_doctor` also reports a
   separate harness-plugin mismatch (`dsh` profile `headless` has hgkda 0.8.29,
   expected 0.9.1); that does not affect the `hgkda triage` CLI, which ran fine from
   the distribution root.

### 2.7 Recommended stage-1 flow for `special_xlogy_`

1. Build a one-call driver from the current candidate (import `workspace/candidate.py`
   and call it once on `A`, `B`, or use the inline template until the candidate
   exists). Keep `A` mutated in place; choose positive `B` for finite values.
2. Capture the representative large case first — fp32 4096x4096 (`timing-11`) — with
   the helper command in §2.4. Expected route: `decision-5` (memory), with
   memory SOL ~89–91%, compute SOL ~10–12%, grid 16384, waves ~8.
3. Capture a small case (`timing-8` fp32 1024 and/or `timing-9` fp32 65536). Expect
   `decision-1` (workload too small) when plausibility passes; if the L2 hit-rate
   noise yields `decision-0`, repeat or interpret the counters directly (pitfall 3).
4. Optionally capture fp16/bf16 4096x4096 to check dtype-specific behavior; note the
   warm-L2 effect (pitfall 4) and keep capture settings identical for comparisons.
5. Cite `facts.json` / `triage.json` as `probe` evidence in the decision record; do
   not report ncu duration as operator latency. If the candidate has multiple kernels
   (e.g. a fallback path or separate launches), profile each kernel separately with
   its own `--kernel regex:<name>` filter and its own one-call driver.

---

## Appendix: artifact index (scratch, outside task dir)

- Driver: `/tmp/xlogy_ncu_driver.py`
- Captures: `/tmp/xlogy-ncu-probes/{fp32-4096,fp32-4096-r2,fp16-4096,fp32-1024,fp32-1024-r2,fp32-65536,fp32-65536-r2,fp32-65536-r3,fp32-4096-warmup2}/{facts.json,triage.json,ncu.csv,ncu.log}`
- Launch-skip check: `/tmp/xlogy-ncu-probes/launch-skip-check.csv` (`grid=16384`, `gpu__time_duration.sum=97408 ns`)
- Old-ncu failure: `/tmp/xlogy-ncu-probes/old-ncu.out` / `old-ncu.err`
- Task-side cross-reference: `baseline.py` (`CUDNN_UNAVAILABLE`, `BASELINES`),
  `provenance/` (FlagGems provenance), `baseline-notes.md` (teammate deliverables).
