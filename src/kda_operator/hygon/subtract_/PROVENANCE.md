# `subtract_` trusted task provenance (`tasks/subtract__bw1000`)

## Identity

- Operator: `subtract_` (in-place `A <- A - alpha * B`, returns `A`), delivered
  contract `operators/subtract_` (CANN scope `main_30`, manifest
  `status: accepted`, delivered `reference_kind` `CANN_native_single_api`,
  retained source sha256
  `462e3f429976dea2cfa95582d0c3df3d153388dff1a25a285659992de5a835d1`).
- Target: Hygon BW1000 DCU (`gfx936`, 80 CUs, 64 GiB HBM, HIP `6.3.26045`,
  torch `2.9.0+das.opt1.dtk2604`, FlagTree Triton `3.6.0`, FlagGems `5.4.0`)
  inside container `kda-torchprof-bw1000` on ssh host `baai-bw1000`, interpreter
  `/flagos/bin/python3`, container device name `BW`.
- Mode: generic trusted task (`hgkda.task/v1`), `gate: "none"`, trusted
  evaluator with remote execution via `remote_eval.py`.  A path review is still
  required before every evaluation.
- Correctness oracle: `reference.py` — the delivered oracle's `subtract_`
  input generation (`gen_inputs`: CPU generator seed -> `torch.randn` ->
  `.to(device, dtype)` -> special-value overwrite of `A`'s first 7 elements ->
  optional `base[..., 0]` strided view; `B` drawn from the same generator after
  `A`; frozen oracle `alpha=0.5`) plus `torch.ops.aten.sub_(A, B, alpha=alpha)`
  on the target (`A.sub_(B, alpha=alpha)` semantics).  It is used for
  values/shape/dtype/alias/gap/stream/offset checks and is NOT the performance
  denominator.
- Performance baseline: `baseline.py` — per-case faster of
  (a) native torch `Tensor.sub_()` (`A.sub_(B, alpha=alpha)`, the same entry
  point as the delivered oracle; ATen native CUDA/HIP kernel, the
  CUDA/cuDNN-class vendor counterpart — cuDNN itself has no `subtract_`/`sub_`
  API), and
  (b) FlagGems 5.4.0 `flag_gems.ops.subtract_.subtract_(A, B, alpha=alpha)`
  (in-place `pointwise_dynamic` `sub_` kernel).  Series key
  `dcu_subtract__best_of_native_torch_flag_gems_5.4.0`.  See
  `baseline-notes.md`.  Scores are comparable only within this `reference_kind`
  on this device series; never compare with CANN (Ascend), NVIDIA
  `native_pytorch`, or other reference kinds.

## Contract copied from the delivery

`definition.json`, `correctness.jsonl` (18 cases) and `timing.jsonl` (12 cases)
are byte-identical copies of the frozen delivered contract
(`operators/subtract_/contracts/`):

| file | sha256 |
| --- | --- |
| `definition.json` | `5eb112cf822fd1faeac69854dabce68e58e780d06d3e722e7bdfae5121a4a694` |
| `correctness.jsonl` | `32bfb2bf3c1e372a1c5a2c268ba4e2d6e0fd5886746e749f0b2ab76985f7035a` |
| `timing.jsonl` | `86e1bf2349551f29a9c97b2d77f00dc064c98455685542f68b21f3cde42a3a1c` |

Delivered source material used as contract/oracle reference (read-only):

| delivery file | sha256 |
| --- | --- |
| `contracts/oracle.py` | `cc544c1bec61a1270da88d9d422f59625759a8095e7cd332cbb91fa74bc6ff90` |
| `references/pytorch/oracle.py` | `75c51df67e5b2258b3d1128020cc59362cad450f9861a82a0fc2646a3f8f9e06` |
| `versions/independent_strict/retained/kernel.py` | `462e3f429976dea2cfa95582d0c3df3d153388dff1a25a285659992de5a835d1` |

Verification: on the target, `reference.gen_inputs` produces inputs that are
identical to the delivered `contracts/oracle.py` `gen_inputs` for all 18
frozen cases (values with `equal_nan`, NaN masks and sign bits for `A` and `B`),
with `alpha = 0.5`; script on the target (`check_ref.py` in the probe scratch `/work/kda-subtract/task`).

The semantics implemented/checked (derived from the delivered contract, oracle
and native ATen operator):

- `run(A, B, *, alpha=1) -> out` is **in-place**: computes `A <- A - alpha * B`
  for every *logical* element of `A` and returns a tensor aliasing the mutated
  input (same data pointer; PyTorch returns `A` itself).  Shape, dtype, device,
  strides, storage_offset and storage remain unchanged; no new tensor is
  allocated.  `alpha` may be passed positionally or by keyword; default `1`.
- `B` is read-only: the candidate must not modify `B`'s storage.
- Arithmetic is fp32-upcast `a - alpha * b` (exactly like the native ATen
  kernel for fp16/bf16 operands); special values: NaN positions stay NaN,
  infinities carry the target reference's sign bits, signed zeros match the
  target reference and the CPU IEEE reference of the same operation.
- Non-contiguous views (`base[..., 0]`, transpose/permute, gappy slices,
  storage_offset slices) only write logical elements; the storage gaps are
  sentinel-filled (`37`) and must remain bit-identical.  `A` and `B` layouts may
  differ (e.g. `B` contiguous while `A` is strided); broadcast `B` (e.g. scalar)
  is supported.
- Empty tensors are a no-op that still returns `A`; 0-d scalars are supported
  (including a 0-d view inside a larger storage); any storage_offset (including
  non-16-byte-aligned element offsets 1/3/7/8) works; the current stream
  (including a non-default caller stream) must be honoured.
- Official tolerance per case: fp16/bf16 `atol=rtol=0.015`, fp32
  `atol=rtol=0.0001`, `equal_nan=true`; supplementary/contract checks
  additionally require exact match with the target reference for non-NaN
  elements and the sign-bit checks above.

## Evaluator (`eval.py`, `remote_eval.py`)

- Official correctness (`official`, 18): the frozen cases (`correctness.jsonl`:
  3 dtypes x {shape [1], [1025], [7,9]} x {contiguous, strided}, `special=True`,
  `alpha=0.5`), each checked against the oracle: tolerance, NaN/inf masks,
  signed-zero/inf signs, alias, metadata, gap guards, `B` untouched, and
  in-place mutation.
- Supplementary (`supplementary`, 63 = 18 official-mirror + 18 fresh-stream +
  27 additional): official mirror, fresh random seeds x 2 streams (including a
  non-default stream), and per-dtype layouts (`empty`, `scalar`, `offset`,
  `transpose`, `slice2d`, `permuted3d`, `tail`), storage-offset alignment
  sequence (0/1/3/7/8) and special values with an independent `B`.
- Contract checks (`contract_checks`, 8): in-place alias/metadata/mutation and
  `B` untouched; repeated calls / no stale cache / alpha forms
  (keyword, default, positional) / interleaved tensors; strided gap protection
  (5 layouts x 3 dtypes); special values + sign bits; empty + 0-d + 0-d view;
  storage offsets/alignment; non-default stream; baseline sanity.
- Timing (`evaluate` only): validates candidate, native, FlagGems and the
  native_aten control on fresh inputs per timing case, then 4-way interleaved
  batch timing (5 warmup, 11 trials, alternating order) and score = geometric
  mean of `min(native_ms, flag_gems_ms) / cand_ms` over the 12 cases.
- `remote_eval.py` pushes the snapshot + candidate to
  `/work/kda-subtract/task-runs/work/<tag>` inside `kda-torchprof-bw1000`,
  serializes on `/work/kda-subtract/gpu.lock`, selects the device with
  `HIP_VISIBLE_DEVICES` (default 0, `KDA_SUBTRACT_DEVICE` override), runs
  `/flagos/bin/python3 eval.py`, and pulls back the JSON evidence.

## Reproduction

```
python3 remote_eval.py preflight --source starter.py --output /tmp/out
python3 remote_eval.py evaluate  --source starter.py --output /tmp/out
```

Starter (round 0) result: preflight 89/89 passed; evaluate `full_passed`,
score = 0.273 (candidate 48-50 us small/medium vs native ~8.4 us; 4096x4096
~83 us fp16/bf16 vs native ~80 us; fp32 ~161 us vs native ~160 us).
