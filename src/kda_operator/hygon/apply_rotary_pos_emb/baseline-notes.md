# Performance baseline provenance — ApplyRotaryPosEmb (BW1000 / DCU)

This task uses a **pinned community SOTA** implementation as the performance
baseline (speedup denominator), per the kernel-design
`references/performance-baseline.md` rules.  CANNBench v2.1.1 golden PyTorch
(`reference.py`) remains the **correctness oracle** only; its latency is
reported as `golden_ms` / `golden_speedup` diagnostics, never as the score
denominator.  This task is a NEW task directory
(`tasks/apply_rotary_pos_emb_bw1000_sota`); the legacy golden-relative task
(`tasks/apply_rotary_pos_emb_bw1000`) and all old run evidence are untouched.

## Pinned implementation

### Primary (all 20 official cases)

| Field | Value |
| --- | --- |
| Package | `flash_attn 2.8.3+das.opt1.dtk2604.torch290` (FlashAttention, Dao-AILab) |
| Upstream | https://github.com/Dao-AILab/flash-attention |
| File | `/flagos/lib/python3.10/site-packages/flash_attn/ops/triton/rotary.py` |
| File sha256 | `fae316921d8385b8596116363de31667cc779436ee629d258ec8076183f73589` |
| Callable | `flash_attn.ops.triton.rotary.apply_rotary(x, cos, sin, interleaved=False, inplace=False)` |
| Kernel | Triton `rotary_kernel` (one launch per q/k tensor) |
| Also shipped as | `flash_attn.layers.rotary.apply_rotary_emb` (autograd wrapper; same kernel, slower by wrapper overhead) |

Constraints of `apply_rotary` (verified in-container):
- `x`: 4D `(batch, seqlen, nheads, headdim)` for the non-varlen path (or 3D
  varlen with `cu_seqlens`); arbitrary strides accepted (kernel reads strides);
  `x.dtype == cos.dtype == sin.dtype` (fp16/bf16/fp32; parameters converted to
  fp32 inside the kernel).
- `cos`/`sin`: 2D `(seqlen_ro, rotary_dim/2)` only, `seqlen_ro >= seqlen`;
  flash_attn calls `.contiguous()` internally so non-contiguous cos/sin are
  accepted; 3D `(B, S, D/2)` tables are NOT an accepted API.
- `headdim <= 256` assert; `rotary_dim <= headdim`; `interleaved=` selects
  GPT-J style vs NeoX/LLaMA half style.
- `inplace=False` returns `torch.empty_like(x)` (fresh, matching input strides).

### Secondary (only where primary cannot express the case)

| Field | Value |
| --- | --- |
| Package | `flag_gems 5.4.0` (commit `g6ed2f3907`; FlagOS, Apache-2.0) |
| Upstream | https://github.com/flagos-ai/FlagGems |
| File | `/flagos/lib/python3.10/site-packages/flag_gems/fused/rotary_embedding.py` |
| File sha256 | `3921b115b70d211a70b4495ec33b16dd3cf23f3147b0e9ad6b552539bae918c7` |
| Callable | `flag_gems.fused.rotary_embedding.apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, rotary_interleaved=False, inplace=False)` |
| Kernel | Triton `apply_rotary_pos_emb_kernel`, one program per token, loops over heads |

Constraints (verified in-container):
- `q`/`k` viewed as `(*, heads, dim)`; with `position_ids=None` it requires 4D
  q and uses `q.shape[-3]` as seq_len, indexing `cos` by `token % seq_len`.
  A transposed non-contiguous BNSD view fails `.view()` ("view size is not
  compatible ..."), so layout=1 is mapped by a metadata transpose to BSND
  first (outputs transposed back and `.contiguous()`).
- `cos`/`sin` 2D `(max_seq_len, D/2)`, `stride(-1) == 1` assert.  3D tables
  are mapped by flattening to `(B*S, D/2)` with `position_ids = arange(B*S)`.
- Any `head_dim` (pads to `max(next_power_of_2(D), 16)`); handles D=2048.

### vLLM 0.24.0+flagos (investigated, not usable as baseline)

`vllm.model_executor.layers.rotary_embedding.common.ApplyRotaryEmb.forward_hip`
first tries `flash_attn.ops.triton.rotary.apply_rotary` and falls back to
PyTorch.  The vLLM `RoPE` layer's `forward_hip`/`forward_cuda` calls
`vllm._custom_ops.rotary_embedding` (`torch.ops._C.rotary_embedding`), but
`vllm._C` is **not importable** in this image: `import vllm._C` raises
`ModuleNotFoundError`.  So the vLLM C++ RoPE op is unavailable, and what vLLM
actually executes on HIP is the flash_attn Triton kernel — the pinned primary
above.  No separate vLLM baseline was defined.

## Baseline adapter `baseline.py`

- File `baseline.py`, sha256 pinned in `eval.py` (`BASELINE_SHA256`).
- Entry: `apply_rotary_pos_emb(query, key, cos, sin, layout=0, rotaryMode="half")`
  — identical signature / call shape to a candidate and to `reference.py`.
- Full-call boundary: argument validation, layout mapping (layout=1: metadata
  transpose BNSD->BSND, kernel, transpose back + `.contiguous()`), cos/sin rank
  handling, output allocation, both q and k kernel launches.  No output/result
  caching; inputs never mutated; outputs are fresh contiguous CUDA tensors.
- Path selection:
  1. `headdim <= 256` and cos/sin expressible as 2D (2D, or 3D with B==1 or
     batch-invariant) -> **flash_attn `apply_rotary`** (all 20 official cases).
  2. Otherwise (supplementary only: `D > 256`, e.g. D=2048; or 3D cos/sin with
     B>1 and batch-varying values) -> **flag_gems `apply_rotary_pos_emb`**.
  3. `reference.py` is never called by the adapter (no golden fallback).
- Probe on device 6: official 20/20 via flash_attn; supplementary 27 flash_attn
  + 9 flag_gems; 0 `reference.py` fallback calls; no flag_gems errors on the
  cases it is asked to handle.

## Why flash_attn `apply_rotary` is the fair full-call counterpart

- Same operator math (`y = x*cos + rotate_half(x)*sin`, half + interleaved) and
  same tensor semantics as the task contract; original dtypes and same CUDA
  inputs; fresh outputs; full call includes dispatch/allocation/layout mapping.
- It is the maintained community SOTA Triton RoPE kernel that vLLM's HIP path
  itself runs (`ApplyRotaryEmb.forward_hip`), and it is the only community
  kernel installed here that handles BNSD layout=1 directly.
- Measured on the 20 official cases (device 6, probe, median of 7 interleaved
  trials, ~50 ms batches):
  - geomean full-call latency: golden PyTorch **1.1918 ms**, flash_attn
    `apply_rotary` **0.2818 ms** (4.23x faster than golden), `apply_rotary_emb`
    0.3335 ms, flag_gems 0.3003 ms (layout-0 cases only; it errors on all 7
    layout=1 cases).
  - flash_attn `apply_rotary` is faster than flag_gems on 18/20 cases (the
    exceptions are layout-0 cases 5/20 where flag_gems is ~0.05–0.12 ms faster
    due to its per-token grid; flash_attn remains the only full-20 coverage
    implementation and its geomean is better).
- The baseline is NOT golden PyTorch, NOT `starter.py`, NOT a hand-written
  microbench, and NOT a partial subgraph.

## Unsupported cases / fallback policy

- Official timed 20: **no fallback**; all via flash_attn.
- Supplementary (untimed, correctness/contract only): D=2048 (2 cases) and 3D
  cos/sin with B>1 (7 cases: 3 `S_3d_cos_*`, 3 `S_noncontig_3d_cos_*`,
  `S_noncontig_bsnd_transposed_fp32_layout0_interleaved`) plus one layout-0
  non-contiguous input case where flag_gems was used because the 3D table was
  batch-varying; all pass the golden checker.
- Fallback to `reference.py` is implemented in neither path; if future logic
  ever needed it, the result metadata records diagnostics per case.  The
  current adapter is fully self-contained on SOTA kernels.

## Install / environment assumptions

- Container image `kda-torchprof-bw1000` on ssh host `baai-bw1000`
  (Hygon BW1000, gfx936, 80 CUs, warp 64, torch 2.9.0 / HIP 6.3.26045,
  FlagTree Triton 3.6.0, `/flagos/bin/python3`).
- `flash_attn 2.8.3+das.opt1.dtk2604.torch290` and `flag_gems 5.4.0`
  pre-installed in `/flagos/lib/python3.10/site-packages`; no extra install
  command needed.
- Environment: `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1`,
  `DTK_VISIBLE_DEVICES=<d> HIP_VISIBLE_DEVICES=<d>`, unset
  `ROCR_VISIBLE_DEVICES`, `TRITON_CACHE_DIR=/work/kda-rope/triton-cache`;
  device serialized by `/work/kda-rope/gpu<d>.lock`.
- The baseline is timed on `cuda:0` inside the container device namespace
  (whatever physical device `KDA_ROPE_DEVICE` maps), same as the candidate.

## Residual risks

- Absolute timings are device-series specific (BW1000, 80 CUs); scores are
  comparable only within `reference_kind`
  `dcu_cannbench_applyrotaryposemb_sota_flash_attn2.8.3_v2.1.1` on the same
  device/harness snapshot.
- flash_attn's kernel has `headdim <= 256` and 2D cos/sin; a future case with
  D>256 timed as official would silently route to the flag_gems secondary
  kernel (different speed character) — noted in result metadata `baseline`.
- Package upgrades in the image would change the pinned sha256; `eval.py`
  verifies `baseline.py` hash only, not package files.  Re-pin and re-probe if
  the image changes.
- The probe numbers external to `evaluate` (e.g. `probe_sota.json`) are
  diagnostic; the authoritative numbers are the preflight/evaluate JSONs.
