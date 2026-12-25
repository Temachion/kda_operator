"""Pinned community SOTA baseline adapter for ApplyRotaryPosEmb (BW1000 / DCU).

This module is the **performance baseline** of the task (the speedup
denominator), NOT the correctness oracle.  Correctness is checked against
``reference.py`` (CANNBench v2.1.1 golden fp64 / native CPU) and the task
contract; this adapter only defines what a candidate is asked to beat.

Primary implementation (pinned community SOTA, installed in the FlagOS
container image on Hygon BW1000):

    flash_attn 2.8.3+das.opt1.dtk2604.torch290
    /flagos/lib/python3.10/site-packages/flash_attn/ops/triton/rotary.py
    sha256 fae316921d8385b8596116363de31667cc779436ee629d258ec8076183f73589
    entry: flash_attn.ops.triton.rotary.apply_rotary(x, cos, sin,
           interleaved=False, inplace=False)

Secondary implementation (used ONLY where the primary cannot express the
case; see below):

    flag_gems 5.4.0 (commit g6ed2f3907)
    /flagos/lib/python3.10/site-packages/flag_gems/fused/rotary_embedding.py
    sha256 3921b115b70d211a70b4495ec33b16dd3cf23f3147b0e9ad6b552539bae918c7
    entry: flag_gems.fused.rotary_embedding.apply_rotary_pos_emb(q, k, cos,
           sin, position_ids=None, rotary_interleaved=False, inplace=False)

Full-call boundary: one Python call to ``apply_rotary_pos_emb`` below,
including argument validation, layout mapping (layout=1 BNSD -> transpose
into flash_attn's BSND convention and transpose back into a fresh contiguous
output), cos/sin rank handling, output allocation and the kernel launch(es)
of both query and key.  The exact same call shape
``apply_rotary_pos_emb(query, key, cos, sin, layout=..., rotaryMode=...)``
and the same original-dtype CUDA inputs as a candidate are timed.

Why flash_attn ``apply_rotary`` is the fair counterpart:
  * It is the maintained, widely used Triton RoPE kernel shipped by the
    FlashAttention project and the default HIP/ROCm path of vLLM's
    ``ApplyRotaryEmb.forward_hip`` (vllm 0.24.0+flagos; ``vllm._C`` is not
    importable in this image, so ``torch.ops._C.rotary_embedding`` is
    unavailable and the flash_attn Triton kernel is what vLLM actually runs).
  * It implements exactly the task math for both rotary modes (half /
    interleaved, ``interleaved=`` flag), accepts 4D BSND activations with
    arbitrary strides, and returns fresh outputs.
  * Per official case (probe on device 6) it beats flag_gems for every layout
    0 case (geomean 0.28 ms vs 0.30 ms) and is the only community kernel that
    handles BNSD layout=1 directly (flag_gems raises "view size is not
    compatible" on a transposed BNSD input), so it is the best available
    full-call SOTA on this backend.

Unsupported cases / fallback policy:
  * Official 20 cases: ALL are handled by flash_attn (2D cos/sin, D<=128,
    contiguous inputs, layout 0/1).  No fallback is used for the timed suite.
  * D > 256 (head_dim; supplementary only, e.g. D=2048): flash_attn asserts
    "Only support headdim <= 256" -> mapped to flag_gems apply_rotary_pos_emb.
  * 3D cos/sin (B, S, D/2) with B > 1 (supplementary only): flash_attn only
    accepts 2D (seqlen_ro, D/2) tables -> mapped to flag_gems by flattening
    the 3D table to (B*S, D/2) and passing position_ids=arange(B*S), because
    flag_gems indexes its table per token (``s_id % seq_len`` when
    position_ids is None; explicit position_ids for flattened batch*seq
    tokens).  For B==1 or batch-invariant tables flash_attn is used directly.
  * Non-contiguous input/output views (supplementary only): flash_attn writes
    the output with the input's strides; when the result is not contiguous the
    adapter calls ``.contiguous()`` on the output so the 2-tuple contract
    (contiguous outputs) is preserved, including the copy cost.
  * The adapter never mutates its inputs and never caches outputs; every call
    allocates fresh output tensors.
  * ``reference.py`` (golden) is NOT called by this adapter.  It is kept for
    correctness checking only.
"""

import torch

# Pinned implementation identity (see baseline-notes.md and PROVENANCE.md).
BASELINE_LABEL = "flash_attn 2.8.3 apply_rotary (Triton) on Hygon BW1000"
BASELINE_REFERENCE_KIND = "dcu_cannbench_applyrotaryposemb_sota_flash_attn2.8.3_v2.1.1"
FLASH_ATTN_ROTARY_PATH = (
    "/flagos/lib/python3.10/site-packages/flash_attn/ops/triton/rotary.py"
)
FLASH_ATTN_ROTARY_SHA256 = (
    "fae316921d8385b8596116363de31667cc779436ee629d258ec8076183f73589"
)
FLAG_GEMS_ROTARY_PATH = (
    "/flagos/lib/python3.10/site-packages/flag_gems/fused/rotary_embedding.py"
)
FLAG_GEMS_ROTARY_SHA256 = (
    "3921b115b70d211a70b4495ec33b16dd3cf23f3147b0e9ad6b552539bae918c7"
)

_FLASH_ATTN_MAX_HEAD_DIM = 256
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _to_2d_cos_sin(cos, sin, batch):
    """Return a 2D (seqlen_ro, D/2) pair for flash_attn, or None if impossible.

    flash_attn.apply_rotary accepts only (seqlen_ro, D/2) tables (same table
    for every batch element).  A 3D (B, S, D/2) table is expressible when
    B == 1 (drop the batch axis) or when all batch elements are identical
    (broadcast-safe).  Otherwise the case is handed to the flag_gems
    secondary path.
    """
    if cos.dim() == 2:
        return cos, sin
    if batch == 1:
        return cos[0], sin[0]
    if bool((cos == cos[0:1]).all()) and bool((sin == sin[0:1]).all()):
        return cos[0], sin[0]
    return None


def _flash_attn_path(query, key, cos, sin, layout, interleaved):
    """Primary SOTA path: flash_attn.ops.triton.rotary.apply_rotary."""
    from flash_attn.ops.triton.rotary import apply_rotary as fa_apply_rotary

    if layout == 0:
        batch, seqlen, nheads, headdim = (int(v) for v in query.shape)
        q_in, k_in = query, key
    else:
        batch, nheads, seqlen, headdim = (int(v) for v in query.shape)
        # flash_attn expects (batch, seqlen, nheads, headdim).  BNSD inputs
        # are mapped by a metadata-only transpose (no copy) and the outputs
        # are transposed back and made contiguous (copy cost included).
        q_in, k_in = query.transpose(1, 2), key.transpose(1, 2)
    pair = _to_2d_cos_sin(cos, sin, batch)
    if pair is None:
        return None
    c2, s2 = pair
    q_out = fa_apply_rotary(q_in, c2, s2, interleaved=interleaved)
    k_out = fa_apply_rotary(k_in, c2, s2, interleaved=interleaved)
    if layout == 1:
        q_out = q_out.transpose(1, 2).contiguous()
        k_out = k_out.transpose(1, 2).contiguous()
    else:
        if not q_out.is_contiguous():
            q_out = q_out.contiguous()
        if not k_out.is_contiguous():
            k_out = k_out.contiguous()
    return q_out, k_out


def _flag_gems_path(query, key, cos, sin, layout, interleaved):
    """Secondary SOTA path: flag_gems.fused.rotary_embedding.apply_rotary_pos_emb.

    flag_gems documents q/k as (*, heads, dim) and cos/sin as (max_seq_len,
    dim//2); with position_ids=None it requires 4D q and uses q.shape[-3] as
    seq_len, replicating the table over batch via ``token % seq_len``.  That
    reproduces the task's 2D (S, D/2) semantics for layout=0 (BSND) and, after
    a metadata transpose, for layout=1 (BNSD).  3D (B, S, D/2) tables are
    expressed by flattening to (B*S, D/2) and passing position_ids = arange
    (B*S) so token ``b*S + s`` reads row ``b*S + s``.
    """
    from flag_gems.fused.rotary_embedding import apply_rotary_pos_emb as fg_rope

    if layout == 0:
        batch, seqlen, nheads, headdim = (int(v) for v in query.shape)
        q_base, k_base = query, key
    else:
        batch, nheads, seqlen, headdim = (int(v) for v in query.shape)
        q_base, k_base = query.transpose(1, 2), key.transpose(1, 2)
    if cos.dim() == 3:
        # Flatten (B, S, D/2) -> (B*S, D/2); flag_gems needs contiguous last
        # dim and contiguous token order.
        c2 = cos.reshape(batch * seqlen, -1)
        s2 = sin.reshape(batch * seqlen, -1)
        pos = torch.arange(batch * seqlen, device=query.device, dtype=torch.int32)
        q3 = q_base.reshape(-1, nheads, headdim)
        k3 = k_base.reshape(-1, nheads, headdim)
        q_out, k_out = fg_rope(
            q3, k3, c2, s2, position_ids=pos,
            rotary_interleaved=interleaved, inplace=False,
        )
        q_out = q_out.view(q_base.shape)
        k_out = k_out.view(k_base.shape)
    else:
        q_out, k_out = fg_rope(
            q_base, k_base, cos.contiguous(), sin.contiguous(),
            position_ids=None, rotary_interleaved=interleaved, inplace=False,
        )
    if layout == 1:
        q_out = q_out.transpose(1, 2).contiguous()
        k_out = k_out.transpose(1, 2).contiguous()
    else:
        if not q_out.is_contiguous():
            q_out = q_out.contiguous()
        if not k_out.is_contiguous():
            k_out = k_out.contiguous()
    return q_out, k_out


def apply_rotary_pos_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layout: int = 0,
    rotaryMode: str = "half",
):
    """Full-call baseline: apply RoPE to query and key with pinned community SOTA.

    Same signature, dtypes, device and output contract as a candidate: returns
    a fresh 2-tuple ``(query_out, key_out)`` of contiguous CUDA tensors with
    the input shapes/dtypes.  Primary path is flash_attn's Triton
    ``apply_rotary``; the flag_gems path covers D>256 and batch-varying 3D
    cos/sin (supplementary only).  No output/result caching.
    """
    if not all(isinstance(t, torch.Tensor) for t in (query, key, cos, sin)):
        raise TypeError("apply_rotary_pos_emb expects four torch.Tensor inputs")
    if layout not in (0, 1):
        raise ValueError(f"layout must be 0 or 1, got {layout!r}")
    if rotaryMode not in ("half", "interleaved"):
        raise ValueError(
            f"rotaryMode must be 'half' or 'interleaved', got {rotaryMode!r}"
        )
    if query.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(
            f"unsupported dtype {query.dtype}; expected float16/bfloat16/float32"
        )
    if key.dtype != query.dtype or cos.dtype != query.dtype or sin.dtype != query.dtype:
        raise ValueError("query, key, cos and sin must share one dtype")
    device = query.device
    if device.type != "cuda":
        raise ValueError("apply_rotary_pos_emb expects CUDA tensors")
    if key.device != device or cos.device != device or sin.device != device:
        raise ValueError("query, key, cos and sin must be on the same device")
    if query.dim() != 4 or key.dim() != 4:
        raise ValueError("query and key must be 4D")
    if tuple(query.shape) != tuple(key.shape):
        raise ValueError("query and key must have the same shape")
    if cos.dim() not in (2, 3) or tuple(cos.shape) != tuple(sin.shape):
        raise ValueError("cos and sin must share a 2D or 3D shape")

    if layout == 0:
        batch, seqlen, nheads, headdim = (int(v) for v in query.shape)
    else:
        batch, nheads, seqlen, headdim = (int(v) for v in query.shape)
    if headdim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {headdim}")
    dim_half = headdim // 2
    if cos.dim() == 2:
        if tuple(cos.shape) != (seqlen, dim_half):
            raise ValueError(
                f"2D cos/sin must have shape {(seqlen, dim_half)}, got {tuple(cos.shape)}"
            )
    else:
        if tuple(cos.shape) != (batch, seqlen, dim_half):
            raise ValueError(
                f"3D cos/sin must have shape {(batch, seqlen, dim_half)}, "
                f"got {tuple(cos.shape)}"
            )

    interleaved = rotaryMode == "interleaved"

    # Primary: flash_attn Triton apply_rotary (all official 20 cases).
    if headdim <= _FLASH_ATTN_MAX_HEAD_DIM:
        out = _flash_attn_path(query, key, cos, sin, layout, interleaved)
        if out is not None:
            return out

    # Secondary: flag_gems Triton kernel (D>256 or batch-varying 3D cos/sin).
    return _flag_gems_path(query, key, cos, sin, layout, interleaved)
