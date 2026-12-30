# `_conj_physical` trusted task provenance (`tasks/conj_physical_bw1000`)

## Identity

- Operator: `_conj_physical` (delivered contract `operators/_conj_physical`,
  CANN scope main_30, delivered `reference_kind`
  `CANN_Copy_Neg_storage_composition`, retained source sha256 `64d85d5b...`).
- Target: Hygon BW1000 DCU (`gfx936`, 80 CUs, HIP 6.3.26045, torch 2.9.0,
  FlagTree Triton 3.6.0) inside container `kda-torchprof-bw1000` on ssh host
  `baai-bw1000`, interpreter `/flagos/bin/python3`.
- Mode: generic trusted task (`hgkda.task/v1`), `gate: "none"`, trusted
  evaluator with remote execution via `remote_eval.py`.  A path review is still
  required before every evaluation.
- Correctness oracle: `reference.py` (the delivered oracle's `conj_physical`
  input generation + `torch.ops.aten._conj_physical` on the target).  It is
  used for values/shape/dtype/layout/alias/stream/offset checks and is NOT the
  performance denominator.
- Performance baseline: `baseline.py` — per-case faster of
  (a) native torch `aten._conj_physical` (vendor CUDA/HIP-class kernel) and
  (b) FlagGems `_conj_physical` orchestration on installed FlagGems 5.4.0
  `copy_` + `conj_physical_kernel`.  Series key
  `dcu_conj_physical_best_of_native_torch_flag_gems_5.4.0`.  See
  `baseline-notes.md`.  Scores are comparable only within this `reference_kind`
  on this device series; never compare with CANN (Ascend), NVIDIA
  `native_pytorch`, or other reference kinds.

## Contract copied from the delivery

`correctness.jsonl` (8 cases) and `timing.jsonl` (6 cases) are byte-identical
copies of the frozen delivered contract (`operators/_conj_physical/contracts/`):

| file | sha256 |
| --- | --- |
| `correctness.jsonl` | `ed26dab39218dcd4f4648de954d1e1b5ea77351e7189d84fee1f8804a6ad07a4` |
| `timing.jsonl` | `da9dfd67469ef6cac80e6361b22f3c32e430b68b1efc31ef1bd27b6ad5e75a81` |
| `definition.json` | `62e782afd80bb63dccdf59e98eadec33b2de28a0df59228f8071f353ab006811` |

The semantics implemented/checked (derived from the delivered oracle and the
native ATen operator):

- ``run(input) -> out``: a **fresh** tensor, never aliasing the input (for
  real dtypes the conjugate is value-identity, but ATen `_conj_physical` still
  returns a copy).
- Layout matches `torch.empty_like(input)` preserve_format: dense inputs keep
  their strides (transpose / permute / channels-last), non-dense views (gappy
  slices, expanded views) materialise a contiguous dense output.
- Complex conjugate-bit semantics: a clear conjugate bit negates the imaginary
  part; a set conjugate bit cancels the negation (output = storage copy).  The
  output always has the conjugate bit cleared.
- Reads the input through its real strides/storage offset, writes the output
  through its own strides, uses the current stream, supports all real dtypes,
  complex64/complex128, empty tensors and 0-d scalars, never mutates the input.

## Evaluator (`eval.py`, `remote_eval.py`)

- Official correctness: the 8 frozen cases (`correctness.jsonl`: float32 and
  complex64, shape [7,9], transpose/conj combinations), exact value comparison
  against the target PyTorch reference, plus shape/dtype/device/stride/
  storage_offset/conjugate-bit/non-alias/input-mutation checks.
- Supplementary: 48 cases over float16/bfloat16/float32/float64/complex64/
  complex128/int8/int16/int32/int64/uint8/bool; contiguous, transpose, permute,
  gappy slice, storage-offset slice, channels-last, empty, scalar; conjugate
  bit set/clear; non-power-of-two and empty shapes.
- Contract checks (8): fresh output/non-alias/no input mutation; layout
  preserve_format; conjugate-bit semantics; special values (±0, ±inf, NaN stay
  exact and NaN/inf status preserved); empty + scalar; storage offsets /
  pointer alignments; non-default stream; baseline sanity (both baselines).
- Timing: 6 official timing cases; 3-way interleaved full-call CUDA-event timing
  (5 warmup, 11 trials, order reversed every trial, 400/200/60 iterations by
  numel); score = geometric mean of
  `min(native_ms, flag_gems_ms) / candidate_ms`.
- The evaluator validates both baselines on all 8 official correctness cases
  and re-checks candidate + both baselines on every timed input before timing.

## Source material

- Delivered contract bundle:
  `operators/_conj_physical/` (contracts, oracle, delivered
  `versions/independent_strict/retained/kernel.py`, sha256 `64d85d5b...`) —
  used as semantics/contract reference only; its Ascend-specific host code is
  not carried into the DCU candidate.
- FlagGems reference implementation:
  `Ascend-Optimization/development/dependencies/third_party/FlagGems`
  commit `28edd388faff9e982e7fbb3a196e54a2eda30e59`, pinned copies under
  `provenance/`; installed runtime kernels from container
  `/flagos/lib/python3.10/site-packages/flag_gems/` (5.4.0).
- Performance baseline details and pinned file hashes: `baseline-notes.md`.

## Notes

- `remote_eval.py` pushes the frozen task snapshot files plus the candidate to
  a fresh directory under `/work/kda-conj/task-runs` inside the container,
  executes under `/work/kda-conj/gpu.lock` with `HIP_VISIBLE_DEVICES` /
  `DTK_VISIBLE_DEVICES` (default 3, override `KDA_CONJ_DEVICE`) and a shared
  Triton cache `/work/kda-conj/triton-cache`, and pulls back only the JSON
  evidence.
- Every produced result binds its `source_sha256` to the exact candidate bytes.
- This is a new task directory; delivered operator evidence and other runs are
  untouched.
