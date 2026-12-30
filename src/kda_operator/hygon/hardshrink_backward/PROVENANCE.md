# `hardshrink_backward` trusted task provenance (`tasks/hardshrink_backward_bw1000`)

## Identity

| Field | Value |
| --- | --- |
| Operator | `hardshrink_backward` — out-of-place gradient of `hardshrink(grad_out, self_t, lambd)` (`torch.ops.aten.hardshrink_backward(grad_out, self_t, lambd)`) |
| Task id | `hardshrink_backward_bw1000` (`tasks/hardshrink_backward_bw1000`) |
| Target | BAAI Hygon BW1000 DCU (`torch` device name `BW`, `gfx936:sramecc+:xnack-`, 80 CUs, 64 GiB HBM, 8 MiB L2) |
| Container / host | `kda-torchprof-bw1000` on ssh host `baai-bw1000`; device index 3 (`HIP_VISIBLE_DEVICES=3`, `DTK_VISIBLE_DEVICES=3`, `ROCR_VISIBLE_DEVICES` unset) |
| Toolchain | `/flagos/bin/python3` (3.10.20), torch `2.9.0` (`2.9.0+das.opt1.dtk2604`), HIP `6.3.26045`, FlagTree Triton `3.6.0`, FlagGems `5.4.0` (container; no `hardshrink_backward` op), cuDNN `2018000` |
| Delivery | `hgkda-kernel-design-web` distribution `0.9.1`, hash `894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f`, `operators/hardshrink_backward/` |
| Delivered selected source | `versions/independent_strict/retained/kernel.py`, sha256 `20432054a1f412574fbdf9f9522d955e26785d7cae14abd2c95a7fbbe20610dd` (manifest `status=accepted`, CANN score `0.9985862160552831`, `reference_kind=CANN_native_single_api`, `formal_cases=30`) |
| Task backend / gate | `backend=dcu`, `gate=none`, threshold `1.0`, formal cases `12` |
| Baseline series | `dcu_hardshrink_backward__best_of_native_torch_flag_gems_5.4.0` (Hygon BW1000 only; never compare with CANN/Ascend or NVIDIA records) |
| Oracle kind | `dcu_hardshrink_backward__pytorch_v1` |

## Contract copied from the delivery

The three contract files were copied **byte-identically** from
`operators/hardshrink_backward/contracts/`:

| file | sha256 |
| --- | --- |
| `definition.json` | `658e991db7544b90491e8e738c7a8b740bc1a199b01b2473af585dcc244e1f29` |
| `correctness.jsonl` | `f18a4b54120b51a58053da7e2bf4ef6759e31734a36d9ba0a2a901631d1bf77f` |
| `timing.jsonl` | `db82d4634cc762acd2046257b0ce78263a4a52c20bbf2b68482ebe2934ffb40f` |

`definition.json` (`api_version v6.2`) declares `hardshrink_backward(grad_out,
self_t, lambd=0.5) -> out`, `effects.mutates=[]`,
`effects.returns_alias_of={}` (out-of-place).  `correctness.jsonl` has 18 cases
(3 dtypes x shapes `[1]`, `[1025]`, `[7, 9]` x `strided` false/true, all
`special: true`); `timing.jsonl` has 12 cases (3 dtypes x shapes `[1024]`,
`[65536]`, `[1048576]`, `[4096, 4096]`, no special values).  Per-dtype frozen
tolerances: fp16/bf16 `atol=rtol=0.015`, fp32 `atol=rtol=0.0001`,
`required_matched_ratio=1.0`, `equal_nan=true`.

**Frozen-oracle subtlety:** the delivered `gen_inputs` overwrites the first
seven logical elements of `self_t` only when `x.numel() >= 7`; the six official
`shape == [1]` cases keep finite randn `self_t` values, the other 12 cases have
`[0., -0., nan, inf, -inf, -1., 1.]` in the first seven logical elements of
`self_t` and pass `grad_out` through at `nan/+inf/-inf` while zeroing the
`|self| <= 0.5` elements.

## Delivery material referenced

| delivery file | sha256 |
| --- | --- |
| `contracts/oracle.py` (copied to `provenance/delivery_contracts_oracle.py`) | `dde19298bee6938e890f51d15f09df0497a3f1b0e9da10669acb743cfa7ea742` |
| `versions/independent_strict/retained/kernel.py` (copied to `provenance/delivered_retained_kernel.py`) | `20432054a1f412574fbdf9f9522d955e26785d7cae14abd2c95a7fbbe20610dd` |
| `references/pytorch/oracle.py` (copied to `provenance/reference_pytorch_oracle.py`) | `e5353146f710ae0c52518c55cdf61b9bc103339233a3ca71027216159ee4c2d6` |
| FlagGems master `src/flag_gems/ops/hardshrink_backward.py` (copied to `provenance/flag_gems_ops_hardshrink_backward.py`, commit `28edd388faff9e982e7fbb3a196e54a2eda30e59`) | `76b98e253b7a22bf76fd0739c96ec317389170499205b24bcafea11486096aeb` |
| FlagGems master `tests/test_hardshrink_backward.py` (copied verbatim) | `eca1865eaac6917adc77c31231a0a0f794831222affaa4ad045862ab2eb343e3` |

## Independent correctness oracle (`reference.py`)

`reference.py` is the **correctness oracle only**, never the performance
denominator:

- `gen_inputs(ctx, device)` mirrors delivered `contracts/oracle.py` for
  `hardshrink_backward`: draws `self_t = torch.randn(shape, generator=gen).to(device, dtype)`,
  overwrites the first 7 logical elements with `[0., -0., nan, inf, -inf, -1., 1.]`
  when `special` and `numel >= 7`, wraps `self_t` as `base[..., 0]` of a fresh
  `(*shape, 2)` storage when `strided`, draws `grad_out = torch.randn(shape,
  generator=gen).to(device, dtype)` from the same CPU generator (contiguous),
  and returns `dict(grad_out=..., self_t=..., lambd=0.5)` — the same keys/values
  as the delivered oracle, so `run(**inputs)` works for reference, baselines
  and the candidate.
- `run(grad_out, self_t, lambd=0.5)` = `torch.ops.aten.hardshrink_backward(grad_out, self_t, lambd)`,
  returning a fresh dense contiguous tensor.
- Semantics: `out = grad_out` where `|self_t| > lambd`, else `0.0`; NaN / +inf
  / -inf in `self_t` pass the gradient through; boundary `|self_t| == lambd`
  yields `0.0`.

## Evaluator (`eval.py`, `remote_eval.py`)

`eval.py` implements two modes: `preflight` (correctness + contract checks +
baseline sanity; writes `preflight.json`) and `evaluate` (same checks, then the
12-case timing and score; writes `result.json`). Candidate loading accepts a
callable named `run` or `hardshrink_backward` with signature
`(grad_out, self_t, lambd=0.5)`.

- **Checks**: official 18/18 at frozen tolerances; supplementary ledger 54 =
  18 official-mirror + 18 fresh-stream rows (9 representative cases: 3 dtypes x
  {contiguous, strided} special shape-`[1025]` + 3 large 4096x4096 timing cases
  x 2 streams) + 18 lambda-parameter rows (3 dtypes x {contiguous, strided} x
  `lambd in {0.5, 0.0, 1.0}` with inputs containing the exact `+/-lambd`
  boundary, `0`, `+/-inf`, `NaN`); contract checks 8 (out-of-place alias/input
  immutability, repeated calls/no cache, strided gap protection, special values
  and boundaries, empty/scalar, storage offsets/alignment, non-default stream,
  baseline sanity); candidate rows additionally require bit-exact non-NaN bits
  vs the reference.
- **Timing boundary**: full Python call `fn(grad_out, self_t, lambd)` for the
  candidate and all pool baselines, CUDA events, 5 warmup rounds, 11 interleaved
  trials, median, iters 400/200/60/20 by numel; independent mutable input
  tensors per implementation; inputs re-validated before timing;
  `baseline_ms = min(native_ms, flag_gems_ms)`; score = geomean of
  `baseline_ms / candidate_ms` over the 12 official timing cases.
