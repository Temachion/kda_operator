"""Pinned community-SOTA performance baseline: FlagGems ``uniform`` kernel.

Provenance (pinned, do not edit):
  Repo    : https://github.com/FlagOpen/FlagGems  (local checkout used:
            /home/songpl/orca/projects/kda/Ascend-Optimization/development/dependencies/third_party/FlagGems)
  Files   : src/flag_gems/ops/uniform.py
            src/flag_gems/utils/random_utils.py (philox_backend_seed_offset,
            uint_to_uniform_float)
            src/flag_gems/runtime/backend/_nvidia/heuristics_config_utils.py
            (uniform_heur_block / uniform_heur_num_warps)
  Entry   : flag_gems.ops.uniform.uniform(self, from_=0.0, to=1.0, *, generator=None)

This adapter is a verbatim inlining of the FlagGems CUDA kernel and its host
prologue, with the two runtime helpers (``torch_device_fn`` and the NVIDIA
heuristic config) replaced by their direct equivalents so the baseline runs
without importing the FlagGems package.  The kernel body, the 4x4 Philox
counter layout, the ``uint_to_uniform_float`` transform, the output-dtype
predecessor clamp and the ``BLOCK``/``num_warps`` heuristic are unchanged.

The call boundary is a full call from python that allocates a new tensor and
launches the Triton kernel, i.e. the same scope as the candidate.
"""
import torch
import triton
import triton.language as tl


try:
    uint_to_uniform_float = tl.uint_to_uniform_float
except AttributeError:

    @triton.jit
    def uint_to_uniform_float(x):
        """Mirror of ``triton.language.uint_to_uniform_float`` (FlagGems copy)."""
        if tl.constexpr(x.dtype == tl.uint32) or tl.constexpr(x.dtype == tl.int32):
            x = x.to(tl.int32, bitcast=True)
            scale = 4.6566127342e-10
        else:
            tl.static_assert(
                tl.constexpr(x.dtype == tl.uint64) or tl.constexpr(x.dtype == tl.int64)
            )
            x = x.to(tl.int64, bitcast=True)
            scale = 1.0842020432385337e-19
        x = tl.where(x < 0, -x - 1, x)
        return x * scale


@triton.jit
def _next_below(x, DT: tl.constexpr):
    """Largest ``DT`` value strictly less than ``x`` (FlagGems ``uniform.py``)."""
    zero = x == 0
    if DT == tl.float32:
        bits = x.to(tl.int32, bitcast=True)
        step = tl.where(x >= 0, -1, 1).to(tl.int32)
        stepped = (bits + step).to(tl.float32, bitcast=True)
        tiny = tl.full((), 1, tl.int32).to(tl.float32, bitcast=True)
        return tl.where(zero, -tiny, stepped).to(tl.float32)
    elif DT == tl.float64:
        bits = x.to(tl.int64, bitcast=True)
        step = tl.where(x >= 0, -1, 1).to(tl.int64)
        stepped = (bits + step).to(tl.float64, bitcast=True)
        tiny = tl.full((), 1, tl.int64).to(tl.float64, bitcast=True)
        return tl.where(zero, -tiny, stepped).to(tl.float64)
    else:
        bits = x.to(tl.int16, bitcast=True)
        step = tl.where(x >= 0, -1, 1).to(tl.int16)
        stepped = (bits + step).to(DT, bitcast=True)
        tiny = tl.full((), 1, tl.int16).to(DT, bitcast=True)
        return tl.where(zero, -tiny, stepped).to(DT)


def _uniform_heur_block(args):
    if args["N"] <= 512:
        return 512
    else:
        return 1024


def _uniform_heur_num_warps(args):
    if args["N"] <= 512:
        return 4
    elif args["N"] <= 1024:
        return 8
    else:
        return 16


@triton.heuristics(
    {
        "BLOCK": _uniform_heur_block,
        "num_warps": _uniform_heur_num_warps,
    }
)
@triton.jit(do_not_specialize=["philox_seed", "philox_offset"])
def uniform_kernel(
    out_ptr,
    N,
    philox_seed,
    philox_offset,
    from_,
    to,
    BLOCK: tl.constexpr,
):
    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    c0 = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    i4 = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    c0 += i4
    _O = c0 * 0
    r0, r1, r2, r3 = tl.philox(philox_seed, c0, c1, _O, _O)
    r0 = uint_to_uniform_float(r0) * (to - from_) + from_
    r1 = uint_to_uniform_float(r1) * (to - from_) + from_
    r2 = uint_to_uniform_float(r2) * (to - from_) + from_
    r3 = uint_to_uniform_float(r3) * (to - from_) + from_
    OUT_DT: tl.constexpr = out_ptr.dtype.element_ty
    to_dt = (r0 * 0.0 + to).to(OUT_DT)
    from_dt = (r0 * 0.0 + from_).to(OUT_DT)
    hi = _next_below(to_dt, OUT_DT)
    hi = tl.where(to_dt > from_dt, hi, to_dt)
    r0 = tl.minimum(r0.to(OUT_DT), hi)
    r1 = tl.minimum(r1.to(OUT_DT), hi)
    r2 = tl.minimum(r2.to(OUT_DT), hi)
    r3 = tl.minimum(r3.to(OUT_DT), hi)
    off_0 = tl.program_id(0) * BLOCK * 4 + tl.arange(0, BLOCK)
    off_1 = off_0 + BLOCK
    off_2 = off_1 + BLOCK
    off_3 = off_2 + BLOCK
    tl.store(out_ptr + off_0, r0, mask=off_0 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_1, r1, mask=off_1 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_2, r2, mask=off_2 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_3, r3, mask=off_3 < N, eviction_policy="evict_first")


UNROLL = 4


def run(self, from_=0.0, to=1.0, *, generator=None):
    """FlagGems ``flag_gems.ops.uniform.uniform``."""
    if from_ > to:
        raise RuntimeError(
            "uniform_ expects to return a [from, to) range, but found "
            f"from={from_:g} > to={to:g}"
        )
    out = torch.empty_like(self)
    N = out.numel()
    grid = (triton.cdiv(N, 1024 * UNROLL),)
    increment = triton.cdiv(N, UNROLL)
    if generator is None:
        gen = torch.cuda.default_generators[torch.cuda.current_device()]
    else:
        gen = generator
    state_copy = gen.get_state()
    c0, c1 = state_copy.view(torch.int64)
    philox_seed, philox_offset = int(c0), int(c1)
    increment = (increment + 3) // 4 * 4
    c1 += increment
    gen.set_state(state_copy)
    uniform_kernel[grid](out, N, philox_seed, philox_offset, from_, to, num_warps=16)
    return out


class Baseline:
    run = staticmethod(run)


def uniform(self, from_=0.0, to=1.0, *, generator=None):
    return run(self, from_, to, generator=generator)
