# Gcd performance baseline notes

This file records the **performance baseline (speedup denominator)** for the Gcd
trusted task, separately from the **correctness oracle**. It follows
`kernel-design/references/performance-baseline.md`.

## Current baseline: FlagGems 5.4.0 built-in Triton gcd

| Role | Artifact | Identity |
| --- | --- | --- |
| Correctness oracle | `reference.py` (verbatim CANNBench v2.1.1 `golden.py`) | `dcu_cannbench_gcd_golden_v2.1.1` |
| Performance baseline | `baseline.py` -> `flag_gems.ops.gcd.gcd(x1, x2)` | `flag_gems_5.4.0_gcd` |
| Candidate | `workspace/candidate.py` (strict Triton) | source SHA bound in every result |
| Diagnostic reference (historical) | `provenance/baseline/baseline_native_torch.py` | `dcu_gcd_perf_pytorch_native_2.9.0` |

The run's `reference_kind` (series key) is `flag_gems_5.4.0_gcd`. Earlier
campaigns used a PyTorch-native adapter (`dcu_gcd_perf_pytorch_native_2.9.0`,
runs r3) and golden-PyTorch-relative timing (runs r1/r2); those series are
preserved unchanged and never mixed with this one.

### Selection
The user explicitly asked to re-run using **FlagGems 5.4.0's built-in Triton
gcd**; this is the priority-1 user-specified implementation in
`performance-baseline.md`. FlagGems 5.4.0 is also the community operator library
present in this FlagOS image (`/flagos/lib/python3.10/site-packages/flag_gems`,
package `flag_gems-5.4.0.dist-info`).

Pinned provenance:
- `flag_gems/ops/gcd.py` sha256
  `ef34191e22eb74ce70e0ae32b20c030561b4b2e7b37a2fa0b634d15455b1aa88`
- `flag_gems/ops/gcd_.py` sha256
  `70fdc57004f02a95ab994549e5b19ca5db98cf98a0b31ea4125cad264ee89276`
- package version `5.4.0`; container `kda-torchprof-bw1000` (`/flagos/bin/python3`),
  torch 2.9.0, HIP 6.3.26045, FlagTree Triton 3.6.0, Hygon BW1000 (`gfx936`).
- Entry at timing: `flag_gems.ops.gcd.gcd(x1, x2)` full call. Environment: no
  extra env vars beyond the evaluator's `DTK_VISIBLE_DEVICES` /
  `HIP_VISIBLE_DEVICES` / `TRITON_CACHE_DIR`.

### Platform compatibility shim (FlagGems source untouched)
On the installed FlagTree 3.6.0 / HIP stack, `triton.language.extra.libdevice`
is remapped by the HCU backend (`get_module_map`) to
`triton.language.extra.hip.libdevice`, which lacks `ffs`, while FlagGems'
`_ctz` calls `libdevice.ffs(x)`. Without a shim, FlagGems gcd fails to compile
for all dtypes (`AttributeError: module 'triton.language.extra.hip.libdevice'
has no attribute 'ffs'`).

`baseline.py` installs an equivalent **`ffs`** overload on the HIP libdevice
module at import time (before importing FlagGems), implemented with the AMD
`v_ffbl_b32` instruction (`v_ffbl_b32` gives 0-based ctz; shim returns 1-based
`ffs` and 0 for input 0; separate int32/int64 paths). This is a task-local host
compatibility shim only; **no FlagGems file is modified**, and `baseline.py`
verifies the pinned `gcd.py` sha256 before use. The shim was validated against
Python reference `ffs` on int32/int64 edge bit patterns (including `0`,
`INT_MIN`, `INT_MAX`, powers of two) and against the golden oracle on the task
cases.

### Full-call boundary
One `baseline.run(x1, x2)` call is `flag_gems.ops.gcd.gcd(x1, x2)`, which
includes:
- `_materialize_inputs`: `torch.promote_types`, `torch.broadcast_tensors`,
  `.contiguous()` on both operands (broadcast operands are materialized as full
  contiguous copies; same-shape contiguous operands are passed through);
- `torch.empty_like(lhs)` output allocation and `.view(shape)`;
- Triton JIT dispatch (`kernel[grid](...)`) and kernel launch (1-D flat kernel:
  int16 `BLOCK=512/warps=4` + INT16_MIN LUT lookup; int32 `512/4`; int64
  `256/4`);
- `_get_i16_min_lut` is built once per device (first call, during warmup) and
  cached; the LUT build calls CPU `torch.gcd` on int16.
This matches the candidate's `gcd(x1, x2)` full-call boundary (Python dispatch +
broadcast handling + allocation + launch). Warmup excludes JIT compilation and
the one-time LUT build; steady-state calls are timed.

### Known contract deviations (declared, reported, non-fatal to timing)
FlagGems 5.4.0 does not match the golden oracle on some `INT_MIN` pairs
(sign-only mismatches):
- official case 4 (`int16`, 8192x8192 full range): **1006 of 67,108,864**
  elements differ by sign;
- supplementary `S_int16_edges`, `S_int32_edges`, `S_int64_edges`: **2 elements
  each** differ by sign.

Root causes in FlagGems 5.4.0:
- int16 path: `_get_i16_min_lut` builds the INT16_MIN LUT with CPU `torch.gcd`
  on int16, whose INT16_MIN results are negative (e.g. `gcd(-32768, 5) -> -1`);
- int32/int64 special path: the signed Euclidean remainder loop returns signed
  remainders, so some INT_MIN pairs yield `-gcd` instead of `+gcd`.

All other cases are bit-exact (19/20 official, 30/33 supplementary), and the 9
candidate contract checks pass for FlagGems too in the probe. `eval.py`
validates the baseline on all 53 cases, reports these as
`baseline.known_deviations` (expected mismatch counts pinned in
`baseline.KNOWN_DEVIATIONS` / `task.json`), and treats only *unexpected*
baseline deviations as fatal. Candidate checks remain strict: the candidate
must match the oracle exactly on all 20 official, all 33 supplementary cases
and all 9 contract checks. Timing is unaffected by the sign bug (same work).

### Observed performance profile (device 3, container kda-torchprof-bw1000)
Batched full-call CUDA-event medians (ms) with candidate `8ee80b0a`:

| case | dtype | numel | FlagGems gcd ms | candidate ms | cand speedup | FlagGems vs torch native |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | int16 | 1,048,576 | 0.1201 | 0.0156 | 7.68x | 2.67x slower |
| 2 | int32 | 4,194,304 | 0.2371 | 0.0614 | 3.86x | 1.29x slower |
| 3 | int64 | 16,777,216 | 1.8504 | 0.3322 | 5.57x | 1.96x slower |
| 4 | int16 | 67,108,864 | 3.5578 | 0.8522 | 4.17x | 1.15x slower |
| 5 | int32 | 33,554,432 | 3.2858 | 0.8140 | 4.04x | 1.23x slower |
| 6 | int64 | 1,046,529 | 0.1098 | 0.0251 | 4.37x | 1.63x slower |
| 7 | int32 | 1,030,189 | 0.1101 | 0.0185 | 5.96x | 8.93x slower |
| 8 | int16 | 1,181,953 | 0.1209 | 0.0157 | 7.69x | 4.21x slower |
| 9 | int64 | 24,779,106 | 2.1835 | 0.4822 | 4.53x | 2.10x slower |
| 10 | int32 | 1,051,137 | 0.1091 | 0.0184 | 5.93x | 1.88x slower |
| 11 | int32 | 1,047,552 | 0.1492 | 0.0178 | 8.38x | 2.17x slower |
| 12 | int16 | 9,684,639 | 0.3233 | 0.1118 | 2.89x | 0.99x faster |
| 13 | int64 | 7,864,320 | 0.7743 | 0.1223 | 6.33x | 1.81x slower |
| 14 | int32 | 1,048,583 | 0.1084 | 0.0171 | 6.35x | 1.90x slower |
| 15 | int32 | 10,912,759 | 0.3875 | 0.1345 | 2.88x | 1.27x slower |
| 16 | int16 | 3,042,039 | 0.1635 | 0.0343 | 4.77x | 1.25x slower |
| 17 | int64 | 1,049,088 | 0.1107 | 0.0281 | 3.93x | 1.51x slower |
| 18 | int32 | 2,089,215 | 0.1482 | 0.0405 | 3.66x | 1.47x slower |
| 19 | int16 | 2,093,567 | 0.1586 | 0.0343 | 4.63x | 1.24x slower |
| 20 | int64 | 10,549,248 | 1.2368 | 0.1886 | 6.56x | 1.86x slower |

Geomean candidate/FlagGems speedup on the probe: **4.98x**. FlagGems is
**1.81x slower** than the PyTorch-native adapter on geomean (it adds Python
dispatch + broadcast materialization and uses a dynamic active-reduction GCD
loop); the native PyTorch adapter is therefore kept only as a historical
diagnostic reference, not as the formal baseline, because the user specified
FlagGems 5.4.0 gcd.

`eval.py`'s per-case `CASE_TIMING_ITERS` were re-tuned so one baseline batch
lasts ~28-31 ms: `{1: 250, 2: 125, 3: 16, 4: 8, 5: 9, 6: 275, 7: 270, 8: 250,
9: 14, 10: 275, 11: 200, 12: 90, 13: 40, 14: 275, 15: 75, 16: 180, 17: 270,
18: 200, 19: 190, 20: 24}`; fallback by numel `(<=2^20: 275, <=2^22: 125,
<=2^24: 35, else 8)`.

### Notes / unresolved
- The score is only comparable within `flag_gems_5.4.0_gcd`, this device and
  harness snapshot; not to PyTorch-native-relative (r3), golden-PyTorch-relative
  (r1/r2), CANN or NVIDIA series.
- The `ffs` shim is a host compatibility adaptation required by this
  FlagTree/HIP stack; on a stack whose HIP libdevice provides `ffs`, the same
  FlagGems `gcd` would run without it. FlagGems source bytes are unchanged and
  sha256-checked at baseline import.
- The known INT_MIN sign deviations are FlagGems 5.4.0 upstream behavior; they
  do not affect timing but mean the baseline is not a bit-exact reference for
  INT_MIN pairs. Any future FlagGems version fixing them should be re-pinned
  and re-profiled as a new `reference_kind`.
