# Provenance — `native_group_norm` RTX 5090 trusted task

- Frozen delivery: `operators/native_group_norm` from HG-KDA distribution
  `0.9.1`, digest `894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f`.
  `definition.json`, `correctness.jsonl`, `timing.jsonl` are byte-identical
  copies of the delivery contract.  `reference.py` is the delivery
  `references/pytorch/oracle.py` (reference_kind `native_pytorch` in the
  delivery; here it is the correctness oracle only, kind
  `rtx5090_native_group_norm__pytorch_v1`).
- Delivered Ascend selected source (`versions/independent_strict/retained/kernel.py`,
  sha `d3fe5725…`) is archived under `provenance/delivered_cann_strict_kernel.py`
  for lineage only; it is an Ascend-targeted source (torch_npu stream path) and
  is NOT an RTX 5090 baseline.
- FlagGems pinned reference: commit `28edd388faff9e982e7fbb3a196e54a2eda30e59`
  (2026-12-25), `src/flag_gems/ops/native_group_norm.py` and
  `src/flag_gems/ops/groupnorm.py` copied byte-identically into
  `provenance/`; `flag_gems_baseline.py` inlines the exact `group_norm_kernel`
  and `group_norm` orchestration (the installed FlagGems package cannot be
  imported standalone on NVIDIA).
- Runtime probe: `step_exec/` (task-local scratch) is excluded from the task
  snapshot via `snapshot.exclude`.
- Device: NVIDIA GeForce RTX 5090 (sm_120), GPU UUID
  `GPU-39f96537-52af-1355-145c-5c129c876f77`; torch 2.14.1+cu130, cuDNN 9.24,
  Triton 3.8.0, CUDA 13.0, driver 580.173.02.
