# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""uniform: in-place-compatible fill of ``[from_, to)`` into a new tensor.

Strict-Triton candidate for the delivered ``operators/uniform`` contract.
The contract: ``run(self, from_=0.0, to=1.0, *, generator=None)`` returns a new
tensor (never aliases ``self``) filled with uniform samples in ``[from_, to)``
in ``self.dtype``; the device generator's ``(seed, offset)`` state advances
deterministically and replaying a saved state reproduces the draw.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _next_below(x, DT: tl.constexpr):
    """Largest ``DT`` value strictly less than ``x`` (bit-level predecessor)."""
    zero = x == 0
    if DT == tl.float32:
        bits = x.to(tl.int32, bitcast=True)
        step = tl.where(x >= 0, -1, 1).to(tl.int32)
        stepped = (bits + step).to(tl.float32, bitcast=True)
        tiny = tl.full((), 1, tl.int32).to(tl.float32, bitcast=True)
        return tl.where(zero, -tiny, stepped).to(tl.float32)
    else:
        bits = x.to(tl.int16, bitcast=True)
        step = tl.where(x >= 0, -1, 1).to(tl.int16)
        stepped = (bits + step).to(DT, bitcast=True)
        tiny = tl.full((), 1, tl.int16).to(DT, bitcast=True)
        return tl.where(zero, -tiny, stepped).to(DT)


@triton.jit
def uniform_kernel(
    out_ptr,
    N,
    philox_seed,
    philox_offset,
    from_,
    to,
    BLOCK: tl.constexpr,
):
    """Philox 4x32 counter-based draw, four samples per counter."""
    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    c0 = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    i4 = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    c0 += i4
    _O = c0 * 0
    r0, r1, r2, r3 = tl.philox(philox_seed, c0, c1, _O, _O)
    r0 = tl.uint_to_uniform_float(r0) * (to - from_) + from_
    r1 = tl.uint_to_uniform_float(r1) * (to - from_) + from_
    r2 = tl.uint_to_uniform_float(r2) * (to - from_) + from_
    r3 = tl.uint_to_uniform_float(r3) * (to - from_) + from_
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
    uniform_kernel[grid](out, N, philox_seed, philox_offset, from_, to, BLOCK=1024, num_warps=16)
    return out


uniform = run
