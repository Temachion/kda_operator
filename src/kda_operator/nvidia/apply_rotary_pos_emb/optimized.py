"""Strict-Triton ApplyRotaryPosEmb starter candidate.

Contract (CANNBench official-tasks v2.1.1 ApplyRotaryPosEmb):

    rotate_half(x) = concat(-x[..., D/2:], x[..., :D/2])        # half
    rotate_half(x) = stack([-x[..., 1::2], x[..., ::2]], -1)     # interleaved
    y = x * cos + rotate_half(x) * sin

    apply_rotary_pos_emb(query, key, cos, sin,
                         layout=0, rotaryMode="half") -> (query_out, key_out)

  * query/key: 4D, layout=0 -> (B,S,N,D), layout=1 -> (B,N,S,D); same shape.
  * cos/sin: (S, D/2) or (B, S, D/2); same shape; D even.
  * dtypes: float16, bfloat16, float32; all four inputs share one dtype.
  * float16/bfloat16 inputs are computed in float32 and cast back, matching
    the golden's compute dtype.  float32 is computed in float32.

This seed implementation is intentionally simple: one generic Triton kernel
handles both layouts, both rotary modes, 2D and 3D cos/sin, and arbitrary
input strides/storage offsets.  The kernel iterates the logical (B,S,N,D)
output order so query/key/cos/sin may be non-contiguous views; outputs are
fresh contiguous `torch.empty` tensors.  Torch is used only for metadata
(shape/stride/dtype/device inspection) and output allocation -- all device
computation and memory access is Triton.
"""

import torch
import triton
import triton.language as tl

_BLOCK = 1024
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit
def _rope_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    total,
    D,
    D2,
    S,
    N,
    q_sb, q_ss, q_sn, q_sd,
    k_sb, k_ss, k_sn, k_sd,
    o_sb, o_ss, o_sn, o_sd,
    c_b, c_s, c_d,
    s_b, s_s, s_d,
    IS_INTERLEAVED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    # Flat logical (B,S,N,D) index -> coordinates.
    d = offs % D
    t = offs // D
    n = t % N
    t2 = t // N
    s = t2 % S
    b = t2 // S

    q_off = b * q_sb + s * q_ss + n * q_sn + d * q_sd
    k_off = b * k_sb + s * k_ss + n * k_sn + d * k_sd
    o_off = b * o_sb + s * o_ss + n * o_sn + d * o_sd

    xq_raw = tl.load(q_ptr + q_off, mask=mask, other=0)
    xk_raw = tl.load(k_ptr + k_off, mask=mask, other=0)
    out_dtype = xq_raw.dtype
    xq = xq_raw.to(tl.float32)
    xk = xk_raw.to(tl.float32)

    if IS_INTERLEAVED:
        d2 = d // 2
        even = (d & 1) == 0
        q_step = tl.where(even, q_sd, -q_sd)
        k_step = tl.where(even, k_sd, -k_sd)
        pq = tl.load(q_ptr + q_off + q_step, mask=mask, other=0).to(tl.float32)
        pk = tl.load(k_ptr + k_off + k_step, mask=mask, other=0).to(tl.float32)
        rq = tl.where(even, -pq, pq)
        rk = tl.where(even, -pk, pk)
    else:
        d2 = tl.where(d < D2, d, d - D2)
        first = d < D2
        q_step = tl.where(first, D2 * q_sd, -D2 * q_sd)
        k_step = tl.where(first, D2 * k_sd, -D2 * k_sd)
        pq = tl.load(q_ptr + q_off + q_step, mask=mask, other=0).to(tl.float32)
        pk = tl.load(k_ptr + k_off + k_step, mask=mask, other=0).to(tl.float32)
        rq = tl.where(first, -pq, pq)
        rk = tl.where(first, -pk, pk)

    c_off = b * c_b + s * c_s + d2 * c_d
    s_off = b * s_b + s * s_s + d2 * s_d
    c = tl.load(cos_ptr + c_off, mask=mask, other=0).to(tl.float32)
    sn = tl.load(sin_ptr + s_off, mask=mask, other=0).to(tl.float32)

    yq = xq * c + rq * sn
    yk = xk * c + rk * sn

    tl.store(q_out_ptr + o_off, yq.to(out_dtype), mask=mask)
    tl.store(k_out_ptr + o_off, yk.to(out_dtype), mask=mask)


def _logical_strides(tensor, layout):
    """Strides of a 4D q/k tensor in logical (B,S,N,D) order."""
    if layout == 0:
        return tuple(int(x) for x in tensor.stride())
    # layout == 1: tensor dims are (B,N,S,D); logical order is (B,S,N,D).
    st = tensor.stride()
    return (int(st[0]), int(st[2]), int(st[1]), int(st[3]))


def _cos_sin_strides(tensor):
    """Strides of a 2D/3D cos/sin tensor in logical (B,S,D/2) order."""
    st = tensor.stride()
    if tensor.dim() == 2:
        return (0, int(st[0]), int(st[1]))
    return (int(st[0]), int(st[1]), int(st[2]))


def apply_rotary_pos_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layout: int = 0,
    rotaryMode: str = "half",
):
    if not all(isinstance(t, torch.Tensor) for t in (query, key, cos, sin)):
        raise TypeError("apply_rotary_pos_emb expects four torch.Tensor inputs")
    if layout not in (0, 1):
        raise ValueError(f"layout must be 0 or 1, got {layout!r}")
    if rotaryMode not in ("half", "interleaved"):
        raise ValueError(f"rotaryMode must be 'half' or 'interleaved', got {rotaryMode!r}")
    if query.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"unsupported dtype {query.dtype}; expected float16/bfloat16/float32")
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
        B, S, N, D = (int(x) for x in query.shape)
    else:
        B, N, S, D = (int(x) for x in query.shape)
    if D % 2 != 0:
        raise ValueError(f"head_dim must be even, got {D}")
    D2 = D // 2
    if cos.dim() == 2:
        if tuple(cos.shape) != (S, D2):
            raise ValueError(f"2D cos/sin must have shape {(S, D2)}, got {tuple(cos.shape)}")
    else:
        if tuple(cos.shape) != (B, S, D2):
            raise ValueError(f"3D cos/sin must have shape {(B, S, D2)}, got {tuple(cos.shape)}")

    q_out = torch.empty(tuple(query.shape), dtype=query.dtype, device=device)
    k_out = torch.empty(tuple(key.shape), dtype=key.dtype, device=device)
    total = int(query.numel())
    if total == 0:
        return q_out, k_out

    q_sb, q_ss, q_sn, q_sd = _logical_strides(query, layout)
    k_sb, k_ss, k_sn, k_sd = _logical_strides(key, layout)
    o_sb, o_ss, o_sn, o_sd = _logical_strides(q_out, layout)
    c_b, c_s, c_d = _cos_sin_strides(cos)
    s_b, s_s, s_d = _cos_sin_strides(sin)

    grid = (triton.cdiv(total, _BLOCK),)
    _rope_kernel[grid](
        query, key, cos, sin, q_out, k_out,
        total, D, D2, S, N,
        q_sb, q_ss, q_sn, q_sd,
        k_sb, k_ss, k_sn, k_sd,
        o_sb, o_ss, o_sn, o_sd,
        c_b, c_s, c_d,
        s_b, s_s, s_d,
        IS_INTERLEAVED=(rotaryMode == "interleaved"),
        BLOCK=_BLOCK,
    )
    return q_out, k_out
