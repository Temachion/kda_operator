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


@triton.jit(do_not_specialize=["philox_seed", "philox_offset", "from_", "to"])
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
_BLOCK = 1024
_WARPS = 16
# Launch plan cache: (dtype, N, device_index, seed_class, offset_class) ->
# (grid, entry).  ``entry`` is _SLOW (ordinary metacall), a ("raw", ...) tuple
# for a scratch-free kernel, or a ("call", launcher, function, metadata) tuple
# for the CudaLauncher call path (see _make_entry); a cached hit re-enters the
# compiled kernel directly with the same argument vector Triton's own run()
# builds, skipping the per-call metacall argument binding and specialization
# hashing.  The compiled kernel is keyed on every property Triton specializes
# on: dtype, N (value divisibility), device, and whether seed/offset need
# 64-bit integers.  The actual output tensor is passed at every launch, so no
# result is cached and the current stream is read per call.
_PLANS = {}
_DRIVER = triton.runtime.driver.active
_GET_STREAM = _DRIVER.get_current_stream
_SLOW = object()
_DUMMY = [None]


def _make_entry(dtype, devidx, n, grid, seed_cls, off_cls):
    """Compile once for this (dtype, n, device, seed type class, offset type
    class) and return the launch entry, or _SLOW.

    Two properties of the Triton 3.8 specialization matter here:
      * ``n`` must be the real element count (the argument vector is
        specialized on the value's divisibility, and N is passed as i32);
      * the integer type of ``philox_seed`` / ``philox_offset`` is inferred
        from the *value*: a value outside the signed 32-bit range compiles as
        i64.  ``seed_cls``/``off_cls`` are 1 when the value needs 64 bits, so
        warmup passes a representative value from the same class.

    The entry is one of:
      * ``("raw", launch, function, coop, pdl, metadata, annotations, sig)``
        when the compiled kernel needs no scratch buffers (global/profile
        scratch are zero and gsan is off): ``CudaLauncher.__call__`` would
        only compute two None scratch pointers, so ``launch`` is called
        directly with the same argument tuple;
      * ``("call", launcher, function, metadata)`` — the ordinary
        ``CudaLauncher.__call__`` path;
      * ``_SLOW`` — the ordinary metacall (a Triton build without a usable
        compiled launcher, or a warmup failure which happens before any device
        submission).
    """
    try:
        compiled = uniform_kernel.warmup(
            _DUMMY[0], n, 0 if seed_cls == 0 else (1 << 32),
            0 if off_cls == 0 else (1 << 32), 0.0, 1.0,
            BLOCK=_BLOCK, num_warps=_WARPS, grid=(grid,)
        )
        launcher = compiled.run
        metadata = compiled.packed_metadata
        if (getattr(launcher, "launch_cooperative_grid", False)
                or getattr(launcher, "launch_pdl", False)
                or getattr(metadata, "debug", False)
                or getattr(launcher, "gsan_enabled", True)):
            return _SLOW
        if (getattr(launcher, "global_scratch_size", 1) == 0
                and getattr(launcher, "profile_scratch_size", 1) == 0
                and hasattr(launcher, "launch")
                and hasattr(launcher, "arg_annotations")
                and hasattr(launcher, "kernel_signature")):
            return ("raw", launcher.launch, compiled.function,
                    launcher.launch_cooperative_grid, launcher.launch_pdl,
                    metadata, launcher.arg_annotations, launcher.kernel_signature)
        return ("call", launcher, compiled.function, metadata)
    except Exception:
        # Compilation/metadata failure happens before any device submission;
        # the ordinary metacall still launches the kernel.
        return _SLOW


def run(self, from_=0.0, to=1.0, *, generator=None):
    if from_ > to:
        raise RuntimeError(
            "uniform_ expects to return a [from, to) range, but found "
            f"from={from_:g} > to={to:g}"
        )
    out = torch.empty_like(self)
    N = out.numel()
    if N == 0:
        return out
    devidx = self.device.index
    if devidx is None:
        devidx = torch.cuda.current_device()
    # Grid and offset advance inlined: grid = cdiv(N, 4096), advance =
    # cdiv(N, 4) rounded up to the multiple of four set_offset requires.
    grid = (N + 4095) >> 12
    if generator is None:
        # torch.cuda.default_generators is rebound by CUDA init, so it is
        # looked up per call rather than hoisted at import time.
        gen = torch.cuda.default_generators[devidx]
    else:
        gen = generator
    # (seed, offset) are the two words of the device generator state.  Reading
    # them through initial_seed()/get_offset() and advancing with set_offset()
    # measured ~4 us cheaper than get_state() + Tensor.view(int64) + int()
    # conversions + set_state(), and yields the same words.
    seed = gen.initial_seed()
    offset = gen.get_offset()
    gen.set_offset(offset + ((((N + 3) >> 2) + 3) & -4))
    key = (
        self.dtype,
        N,
        devidx,
        0 if -2147483648 <= seed <= 2147483647 else 1,
        0 if -2147483648 <= offset <= 2147483647 else 1,
    )
    plan = _PLANS.get(key)
    if plan is None:
        _DUMMY[0] = out
        entry = _make_entry(self.dtype, devidx, N, grid, key[3], key[4])
        plan = (grid, entry)
        if len(_PLANS) > 256:
            _PLANS.clear()
        _PLANS[key] = plan
    grid, entry = plan
    if entry is _SLOW:
        uniform_kernel[(grid,)](out, N, seed, offset, from_, to,
                                BLOCK=_BLOCK, num_warps=_WARPS)
    elif entry[0] == "raw":
        (_, launch, function, coop, pdl, metadata, annotations,
         signature) = entry
        launch(grid, 1, 1, _GET_STREAM(devidx), function, coop, pdl, metadata,
               None, None, None, None, None, annotations, signature,
               (out, N, seed, offset, from_, to, _BLOCK))
    else:
        (_, launcher, function, metadata) = entry
        launcher(grid, 1, 1, _GET_STREAM(devidx), function, metadata,
                 None, None, None, out, N, seed, offset, from_, to, _BLOCK)
    return out


uniform = run
