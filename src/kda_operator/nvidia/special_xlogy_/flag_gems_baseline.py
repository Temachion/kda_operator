"""Self-contained FlagGems 28edd388 ``special_xlogy_`` full-call baseline adapter for RTX 5090.

This module is an audit-friendly, **self-contained** transcription of the pinned
FlagGems implementation at commit ``28edd388faff9e982e7fbb3a196e54a2eda30e59``:

    flag_gems.ops.special_xlogy.special_xlogy_(A, B)
      -> special_xlogy_func(A, B, out0=A)
         with @pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
              @triton.jit def special_xlogy_func(x, y):
                  x_fp32 = x.to(tl.float32); y_fp32 = y.to(tl.float32)
                  y_is_nan = y_fp32 != y_fp32; x_is_zero = x_fp32 == 0.0
                  log_y = tl_extra_shim.log(y_fp32); prod = x_fp32 * log_y
                  return tl.where(y_is_nan, float("nan"),
                                  tl.where(x_is_zero, 0.0, prod))

It exposes ``flag_gems_run(A, B) -> A`` (in-place, returns the mutated ``A``
alias; ``B`` is read-only) and never imports ``flag_gems``, never calls
``flag_gems.enable()`` and never monkeypatches torch dispatch.  The FlagGems
package cannot run in the device venv as-is under Triton 3.8 (see below), so the
adapter carries the generated orchestration and kernel code directly, with the
*minimal* Triton 3.8 fixes.

What is reproduced (NS = NVIDIA codegen config of FlagGems 28edd388)
---------------------------------------------------------------------
* ``CODEGEN_COFIGS[vendors.NVIDIA]``: ``max_tile_size=512``,
  ``max_grid_size=(65536, 65536, 65536)``, ``prefer_block_pointer=True``,
  ``prefer_1d_tile=False`` (``int(triton.__version__[0]) < 3`` is False for
  Triton 3.8), ``balance_grid=False``; default warp heuristic
  ``tile_size < 2048 -> 4``.
* ``PointwiseDynamicFunction.prepare_args`` for ``is_tensor=[True, True]``:
  the two tensor inputs ``in0=A``, ``in1=B`` are positional and ``out0=A`` is
  the in-place output; there is no scalar input, so the generated kernel has
  no ``val0`` parameter and no ``do_not_specialize`` list.  ``use_fast_path``
  (same shape and [all C-contiguous or (same stride and non-overlapping-and-
  dense)]) -> collapse the task space to ``shape=(numel,), strides=(1,),
  ndim=1``; otherwise the rank-generic ``broadcast_shapes``/
  ``broadcasted_stride`` path with one ``StridedBuffer`` per operand (``B``
  broadcast to the ``A`` task shape via zero strides).
* The generated rank-N wrapper: ``special_xlogy_func_wrapper_rank_N(in0, in1,
  /, *, out0)``, ``heuristics_for_tile_size(512, *shape)``,
  ``tile_size = prod(tile_sizes)``, ``num_tiles = prod(cdiv)``,
  ``num_ctas = min(65536, num_tiles)``, ``tiles_per_cta = cdiv(num_tiles,
  num_ctas)``, ``num_warps = heuristics_for_num_warps(tile_size)``,
  ``grid=(num_ctas, 1, 1)``, ``stride_order`` for rank >= 2, device guard,
  block-pointer launch.
* The generated rank-N block-pointer kernel(s) (scalar fn ``special_xlogy_func
  (x, y)``), emitted from a literal transcription of
  ``KernelGenerator.gen_body_one_tile_per_cta_with_bptr`` /
  ``gen_body_gsl_with_bptr`` (monolithic ``one_tile_per_cta`` branch and
  grid-stride-loop branch) for any rank N, with ``in0``/``in1`` input block
  pointers and ``out0`` output block pointer.
* ``tl_extra_shim``: on NVIDIA FlagGems 28edd388 ``runtime/backend/__init__.py``
  ``set_tl_extra_backend_module`` computes
  ``extra_name = vendor_info.triton_extra_name or _state.device_name`` -> the
  NVIDIA vendor info has ``device_name="cuda"`` -> ``triton.language.extra.
  cuda.libdevice``.  Triton 3.8 exposes it as
  ``from triton.language.extra.cuda import libdevice`` (the bare
  ``triton.language.extra.libdevice`` attribute does not exist on 3.8).  The
  upstream generated module resolves ``tl_extra_shim`` through the scalar
  function's ``__globals__`` copy; this adapter injects the same CUDA libdevice
  module into the generated kernel namespace.
* ``PointwiseDynamicFunction._call_real_impl`` bookkeeping: cached overload
  lookup, cuda-graph capture check and output-buffer recording.
* A faithful stand-in for the generated kernel's ``@libentry()`` launch layer
  (FlagGems ``utils/libentry.py`` ``LibEntry.run``): per-call argument
  collection / specialization key / kernel-cache lookup / launch.  The real
  upstream full call pays this host cost, so the baseline reproduces it
  instead of timing a bare ``kernel[grid](...)`` launch.

Upstream failures on this exact stack (RTX 5090, torch 2.14.1+cu130,
triton 3.8.0), reproduced and recorded in ``baseline-notes.md``
-------------------------------------------------------------------
1. ``import flag_gems`` with ``PYTHONPATH=FlagGems/src`` raises
   ``ModuleNotFoundError: No module named 'sqlalchemy'`` (via
   ``flag_gems/fused/add_rms_norm.py`` -> ``utils/libentry.py`` ->
   ``utils/models/sql.py``).  Pointing ``PYTHONPATH`` at a cached sqlalchemy
   allows the import, but FlagGems logs
   ``[INFO] : FlagGems Unsupported GPU arch NVIDIA GeForce RTX 5090
   specialization`` and has no RTX 5090 arch specialization (generic NVIDIA
   ops are used).
2. First ``special_xlogy_(A, B)`` call: the generated block-pointer kernel
   fails to compile under Triton 3.8:
   ``triton.compiler.errors.CompilationError ... AttributeError("'_aggregate_type'
   object has no attribute 'element_ty'")`` at
   ``tl.store(out0_bptr, out0.to(out0_bptr.type.element_ty), ...)``.
   Minimal fix: use the original pointer dtype on the store side too:
   ``out0.to(out0_ptr.type.element_ty)`` (the load side of the same generated
   kernel already uses ``in0_ptr.type.element_ty``/``in1_ptr.type.element_ty``).
   This module emits the fixed line.
3. Second (host-side) call on the same compiled kernel: FlagGems'
   ``LibEntry.run`` cache-hit fast path passes only non-constexpr args
   (``*k_args.values()``) to ``CompiledKernel[grid]``; the Triton 3.8 C
   launcher expects one positional slot per kernel parameter (constexpr slots
   included).  The upstream guard only handled Triton 3.3-3.6, so 3.8 hits the
   broken branch: ``TypeError: 'SourceFileLoader' object cannot be interpreted
   as an integer``.  The ``_LibEntryLauncher`` below passes all parameters in
   declaration order (constexpr values included), the minimal Triton 3.8
   equivalent of the 3.3-3.6 branch.

Semantics
---------
``special_xlogy_func(x, y)`` computes in float32:
``y`` NaN -> NaN (regardless of ``x``, even ``x == 0``); else ``x == 0`` ->
``+0.0`` (even for ``y`` in {0, -0, +inf, -inf, negative}); else
``x * log(y)`` (with ``log`` from CUDA libdevice).  This matches the ATen
``xlogy_`` CUDA kernel on the frozen special-value set, including
``(x=0, y=NaN) -> NaN``, ``(x=NaN, y=0) -> NaN`` and ``(x=inf, y=1) -> NaN``
(``inf * 0``); the result is cast to the output dtype on store.

Known limitations
-----------------
* ``numel > INT32_MAX``: FlagGems flips ``prefer_block_pointer`` off for that
  case and would generate a non-block-pointer kernel; not supported here.
* ``B`` as a Python scalar is handled by upstream
  ``special_xlogy_tensor_scalar`` (a separate generated op) which is not
  transcribed here (the frozen contract and the candidate contract are tensor
  ``B``; ``flag_gems_run`` requires a ``torch.Tensor`` ``B``).
* non-contiguous / strided tensors and broadcasting are handled (rank-generic
  path); contiguous and non-overlapping-dense tensors of any rank use the
  rank-1 fast path.

Usage
-----
    from flag_gems_baseline import flag_gems_run
    out = flag_gems_run(A, B)   # in-place, out is A
"""
from __future__ import annotations

import inspect
import linecache
import math
import threading
from collections import OrderedDict
from typing import Union

import torch
import triton
import triton.language as tl
# NVIDIA FlagGems 28edd388 tl_extra_shim = triton.language.extra.cuda.libdevice
# (backend.set_tl_extra_backend_module: extra_name = "cuda").  On Triton 3.8
# the bare `triton.language.extra.libdevice` attribute does not exist.
from triton.language.extra.cuda import libdevice as tl_extra_shim

__all__ = ["flag_gems_run", "flag_gems_available"]

# ---------------------------------------------------------------------------
# FlagGems 28edd388 NVIDIA codegen configuration (codegen_config_utils.py)
# ---------------------------------------------------------------------------
_FG_MAX_TILE_SIZE = 512
_FG_MAX_GRID_SIZE = (65536, 65536, 65536)
_FG_PREFER_BLOCK_POINTER = True
_FG_PREFER_1D_TILE = False  # int(triton.__version__[0]) < 3  -> False on 3.8
_FG_BALANCE_GRID = False
_FG_INT32_MAX = torch.iinfo(torch.int32).max
torch_device_fn = torch.cuda  # FlagGems runtime.torch_device_fn for the NVIDIA backend


def flag_gems_available() -> bool:
    """Whether upstream ``flag_gems`` is importable in the current environment.

    Informational only: this adapter is self-contained and never needs the
    upstream package (which cannot import without sqlalchemy or run under
    Triton 3.8 without the two compatibility fixes documented in the module
    docstring).  Upstream failure therefore falls back transparently to the
    self-contained transcription, which is the only execution path.
    """
    try:
        import flag_gems  # noqa: F401
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# FlagGems utils.shape_utils / codegen_config_utils helpers (verbatim logic)
# ---------------------------------------------------------------------------
def _heuristics_for_tile_size(max_tile_size, *sizes):
    ndim = len(sizes)
    tile_sizes = [0 for _ in range(ndim)]
    for i in range(ndim):
        size = sizes[ndim - 1 - i]
        tile_size = min(max_tile_size, triton.next_power_of_2(size))
        tile_sizes[ndim - 1 - i] = tile_size
        max_tile_size = max(1, max_tile_size // tile_size)
    return tuple(tile_sizes)


def _heuristics_for_num_warps(tile_size):
    """NVIDIA default heuristic (``default_heuristics_for_num_warps``)."""
    if tile_size < 2048:
        return 4
    if tile_size < 4096:
        return 8
    return 16


def _stride_order(strides):
    # handles negative strides like upstream
    return sorted(range(len(strides)), key=lambda i: abs(strides[i]))


def _broadcast(s1, s2):
    r1 = len(s1)
    if r1 == 0:
        return s2
    r2 = len(s2)
    if r2 == 0:
        return s1
    s1, s2 = (s1, s2) if r1 >= r2 else (s2, s1)
    r1, r2 = (r1, r2) if r1 >= r2 else (r2, r1)
    d = r1 - r2
    s = list(s1)
    for i in range(r2):
        if s1[d + i] == 1:
            s[d + i] = s2[i]
        elif s2[i] == 1:
            s[d + i] = s1[d + i]
        elif s2[i] == s1[d + i]:
            s[d + i] = s2[i]
        else:
            raise ValueError(f"Unbroadcastable {s1} and {s2}")
    return tuple(s)


def _broadcast_shapes(shapes):
    if len(shapes) == 0:
        return ()
    shape = shapes[0]
    for s in shapes[1:]:
        shape = _broadcast(shape, s)
    return shape


def _broadcasted_stride(shape, stride, new_shape):
    r1, r2 = len(shape), len(new_shape)
    d = r2 - r1
    new_stride = [0 for _ in range(r2)]
    for i in range(r1):
        new_stride[d + i] = 0 if (shape[i] == 1 and new_shape[d + i] > 1) else stride[i]
    return tuple(new_stride)


def _all_the_same_shape(tensors):
    shape = tensors[0].shape
    return all(item.shape == shape for item in tensors[1:])


def _all_c_contiguous(tensors):
    return all(tensor.is_contiguous() for tensor in tensors)


def _all_the_same_stride(tensors):
    stride = tensors[0].stride()
    return all(item.stride() == stride for item in tensors[1:])


# ---------------------------------------------------------------------------
# FlagGems 28edd388 StridedBuffer (subset used by the generated code/launcher)
# ---------------------------------------------------------------------------
class _StridedBuffer:
    """Drop-in reinterpretation view used by ``pointwise_dynamic`` generated code."""

    __slots__ = ("_base", "dtype", "offset", "_data_ptr", "shape", "_strides", "device", "ndim")

    def __init__(self, base, shape=None, strides=None, dtype=None, offset=0):
        self._base = base
        self.dtype = dtype or base.dtype
        self.offset = offset
        if offset == 0:
            self._data_ptr = self._base.data_ptr()
        else:
            self._data_ptr = self._base.data_ptr() + self.dtype.itemsize * offset
        self.shape = tuple(shape if shape is not None else self._base.shape)
        self._strides = tuple(strides if strides is not None else self._base.stride())
        self.device = self._base.device
        self.ndim = len(self.shape)

    def stride(self):
        return self._strides

    def size(self):
        return self.shape

    def element_size(self):
        return self.dtype.itemsize

    def numel(self):
        return math.prod(self.shape)

    def dim(self):
        return self.ndim

    def unwrap(self):
        return self._base

    def data_ptr(self):
        return self._data_ptr

    def untyped_storage(self):
        return self._base.untyped_storage()


# ---------------------------------------------------------------------------
# Generated block-pointer kernel source, transcribed from FlagGems 28edd388
# KernelGenerator.codegen_nd_tile_with_bptr (NVIDIA: bptr, no 1d tile).
# Two tensor inputs (in0, in1) and one output (out0 = in-place A); there is no
# scalar input, so the generated kernel is decorated with plain @triton.jit (no
# do_not_specialize list).  The only change vs upstream is the store-side
# element_ty fix:
#   out0.to(out0_bptr.type.element_ty) -> out0.to(out0_ptr.type.element_ty)
# and the @libentry() decorator is replaced by the _LibEntryLauncher shim.
# ---------------------------------------------------------------------------
def _tuple_content(items):
    """FlagGems ``_tuple_content``: 1-tuple gets a trailing comma, others don't."""
    items = list(items)
    if len(items) == 0:
        return ""
    if len(items) == 1:
        return f"{items[0]},"
    return ", ".join(items)


def _render_rank_kernel_source(ndim: int) -> str:
    """Render the generated module (scalar fn + rank-N block-pointer kernel).

    The emitted kernel text is a byte-for-byte transcription of FlagGems
    ``KernelGenerator.codegen_nd_tile_with_bptr`` for the two-tensor,
    single-output ``special_xlogy_func(x, y)`` case, except that (a) the
    upstream ``@libentry()`` decorator is replaced by the ``_LibEntryLauncher``
    shim and (b) the store-side ``out0_bptr.type.element_ty`` is emitted as
    ``out0_ptr.type.element_ty`` (Triton 3.8 fix).  Validated against
    ``provenance/generated_special_xlogy_rank{1,2,3}_bptr_t512.patched.py``.
    """
    shape = _tuple_content(f"s{j}" for j in range(ndim))
    offsets = _tuple_content(f"offset{j}" for j in range(ndim))
    tile_sizes = _tuple_content(f"tile_size{j}" for j in range(ndim))
    in0_strides = _tuple_content(f"in0_stride{j}" for j in range(ndim))
    in0_order = _tuple_content(f"in0_stride_order{j}" for j in range(ndim))
    in1_strides = _tuple_content(f"in1_stride{j}" for j in range(ndim))
    in1_order = _tuple_content(f"in1_stride_order{j}" for j in range(ndim))
    out_strides = _tuple_content(f"out0_stride{j}" for j in range(ndim))
    out_order = _tuple_content(f"out0_stride_order{j}" for j in range(ndim))

    src = []
    src.append("import triton")
    src.append("import triton.language as tl")
    src.append("")
    src.append("@triton.jit")
    src.append("def special_xlogy_func(x, y):")
    src.append("    # special_xlogy(x, y) = x * log(y) but returns 0 when x == 0 (even if y is 0)")
    src.append("    # But if y is NaN, return NaN (regardless of x)")
    src.append("    # Use float32 for computation")
    src.append("    x_fp32 = x.to(tl.float32)")
    src.append("    y_fp32 = y.to(tl.float32)")
    src.append("    # Check if y is NaN (NaN != NaN is True)")
    src.append("    y_is_nan = y_fp32 != y_fp32")
    src.append("    # Check if x is zero")
    src.append("    x_is_zero = x_fp32 == 0.0")
    src.append("    # Compute log(y) - may produce inf/-inf/nan")
    src.append("    log_y = tl_extra_shim.log(y_fp32)")
    src.append("    # Compute product")
    src.append("    prod = x_fp32 * log_y")
    src.append("    # If y is NaN, return NaN (regardless of x)")
    src.append("    # Else if x is 0, return 0 (even if y is 0 or inf)")
    src.append("    # Else return x * log(y)")
    src.append('    return tl.where(y_is_nan, float("nan"), tl.where(x_is_zero, 0.0, prod))')
    src.append("")
    src.append("@triton.jit")
    src.append(f"def special_xlogy_func_kernel_rank_{ndim}(")
    src.append("    in0_ptr: tl.tensor, # of tl.pointer_type")
    src.append("    in1_ptr: tl.tensor, # of tl.pointer_type")
    src.append("    out0_ptr: tl.tensor, # of tl.pointer_type")
    src.append(
        "    " + ", ".join(f"in0_stride{j}: tl.constexpr" for j in range(ndim)) + ", # strides for in0"
    )
    src.append(
        "    "
        + ", ".join(f"in0_stride_order{j}: tl.constexpr" for j in range(ndim))
        + ", # stride order for in0"
    )
    src.append(
        "    " + ", ".join(f"in1_stride{j}: tl.constexpr" for j in range(ndim)) + ", # strides for in1"
    )
    src.append(
        "    "
        + ", ".join(f"in1_stride_order{j}: tl.constexpr" for j in range(ndim))
        + ", # stride order for in1"
    )
    src.append(
        "    " + ", ".join(f"out0_stride{j}: tl.constexpr" for j in range(ndim)) + ", # strides for out0"
    )
    src.append(
        "    "
        + ", ".join(f"out0_stride_order{j}: tl.constexpr" for j in range(ndim))
        + ", # stride order for out0"
    )
    src.append(
        "    " + ", ".join(f"s{j}" for j in range(ndim)) + ", # task_space"
    )
    src.append("    num_tasks,")
    src.append("    tiles_per_cta: int,")
    src.append(
        "    " + ", ".join(f"tile_size{j}: tl.constexpr" for j in range(ndim)) + ","
    )
    src.append("    one_tile_per_cta: tl.constexpr,")
    src.append("):")

    def body(indent):
        lines = []
        # pid multi index reconstruction: c ordering, right axes changes fastest
        lines.append(
            f"{indent}# pid multi index recontruction: we use c ordering, right axes changes fastest"
        )
        for i in reversed(range(ndim)):
            if i > 0:
                lines.append(f"{indent}tile_id{i} = tile_id % num_tiles{i}")
                lines.append(f"{indent}tile_id //= num_tiles{i}")
            else:
                lines.append(f"{indent}tile_id{i} = tile_id")
        lines.append("")
        lines.append(f"{indent}# tile offsets")
        for i in range(ndim):
            lines.append(f"{indent}offset{i} = (tile_id{i} * tile_size{i}).to(tl.int32)")
        lines.append(f"{indent}# loads")
        lines.append(
            f"{indent}in0_bptr = tl.make_block_ptr(in0_ptr, ({shape}), ({in0_strides}), "
            f"({offsets}), ({tile_sizes}), order=({in0_order}))"
        )
        lines.append(
            f"{indent}in0 = tl.load(in0_bptr, boundary_check=({in0_order})).to(in0_ptr.type.element_ty) "
            "# workaround the bug on bool, we should use the original pointer's dtype(instead of block pointer's)"
        )
        lines.append(
            f"{indent}in1_bptr = tl.make_block_ptr(in1_ptr, ({shape}), ({in1_strides}), "
            f"({offsets}), ({tile_sizes}), order=({in1_order}))"
        )
        lines.append(
            f"{indent}in1 = tl.load(in1_bptr, boundary_check=({in1_order})).to(in1_ptr.type.element_ty) "
            "# workaround the bug on bool, we should use the original pointer's dtype(instead of block pointer's)"
        )
        lines.append("")
        lines.append(f"{indent}# compute")
        lines.append(f"{indent}out0 = special_xlogy_func(in0, in1)")
        lines.append("")
        lines.append(
            f"{indent}# stores, note that store to block pointer does not automatically cast the value to the pointer's dtype"
        )
        lines.append(
            f"{indent}out0_bptr = tl.make_block_ptr(out0_ptr, ({shape}), ({out_strides}), "
            f"({offsets}), ({tile_sizes}), order=({out_order}))"
        )
        # Triton 3.8 fix: out0_ptr.type.element_ty (upstream: out0_bptr.type.element_ty)
        lines.append(
            f"{indent}tl.store(out0_bptr, out0.to(out0_ptr.type.element_ty), boundary_check=({out_order}))"
        )
        return lines

    src.append("    pid = tl.program_id(0).to(tl.int64)")
    src.append(
        "    " + "\n    ".join(f"num_tiles{j} = tl.cdiv(s{j}, tile_size{j})" for j in range(ndim))
        if ndim > 0 else ""
    )
    src.append("    if one_tile_per_cta: # monolitic kernel style")
    src.append("        tile_id = pid")
    src.extend(body("        "))
    src.append("    else: # grid-stride-loop style kernel")
    src.append("        num_ctas = tl.num_programs(0).to(tl.int64)")
    src.append("        for j in range(0, tiles_per_cta):")
    src.append("            tile_id = pid + j * num_ctas")
    src.extend(body("            "))
    src.append("")
    return "\n".join(src)


_RANK_KERNELS = {}


def _get_rank_kernel(ndim: int):
    """Lazily materialize the rank-N kernel through ``linecache`` (no file writes)."""
    kernel = _RANK_KERNELS.get(ndim)
    if kernel is not None:
        return kernel
    src = _render_rank_kernel_source(ndim)
    filename = f"<flag_gems_baseline_generated_special_xlogy_rank_{ndim}>"
    linecache.cache[filename] = (len(src), None, src.splitlines(keepends=True), filename)
    ns = {
        "__name__": f"_fg_baseline_gen_rank_{ndim}",
        "__file__": filename,
        # Upstream generated modules resolve tl_extra_shim via the scalar
        # function's __globals__ copy; inject the same CUDA libdevice module.
        "tl_extra_shim": tl_extra_shim,
    }
    exec(compile(src, filename, "exec"), ns)
    kernel = ns[f"special_xlogy_func_kernel_rank_{ndim}"]
    _RANK_KERNELS[ndim] = kernel
    return kernel


# ---------------------------------------------------------------------------
# LibEntry-equivalent launch layer (FlagGems utils/libentry.py LibEntry.key/run)
# ---------------------------------------------------------------------------
def _descriptor_cache_key(arg):
    # Mirrors libentry._descriptor_cache_key.  No TensorDescriptor is passed for
    # this pointwise kernel (args are StridedBuffer + ints), so the upstream
    # helper resolves to the identity for every launch argument.
    return arg


class _LibEntryLauncher(triton.KernelInterface):
    """Literal transcription of FlagGems 28edd388 ``LibEntry`` for the
    ``special_xlogy_func_kernel_rank_N`` kernel (two tensor inputs, one
    output; no scalar input and hence no ``do_not_specialize`` arguments).

    Upstream ``@libentry()`` decorates the generated kernel.  Per call,
    ``LibEntry.run`` rebuilds the argument classification lists, computes the
    specialization key, looks up its kernel cache, and launches the compiled
    Triton kernel directly with one positional slot per kernel parameter
    (constexpr slots included -- the Triton 3.8 fix for the upstream 3.3-3.6
    version guard that 3.8 falls outside of).  Reproducing this per-call host
    work is what makes ``flag_gems_run`` a faithful FlagGems full-call timing.
    """

    def __init__(self, fn):
        self.fn = fn
        self.arg_names = fn.arg_names
        self.divisibility = 16
        self.kernel_cache = tuple(dict() for _ in range(torch.cuda.device_count()))
        self._has_flagtune_tuner = False
        self._cpu_cache = dict()
        self.jit_function = fn
        self.specialize_indices = [
            p.num for p in fn.params if not p.is_constexpr and not p.do_not_specialize
        ]
        self.do_not_specialize_indices = [
            p.num for p in fn.params if not p.is_constexpr and p.do_not_specialize
        ]
        self.lock = threading.Lock()
        self.signature = fn.signature

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.run(grid=grid, warmup=False, *args, **kwargs)

    def key(self, spec_args, dns_args, const_args):
        def spec_arg(arg):
            if hasattr(arg, "data_ptr"):
                # device.vendor_name == "nvidia": no hygon/HIP tensor spec branch
                return (arg.dtype, arg.data_ptr() % self.divisibility == 0)
            return (type(arg), arg)

        def dns_arg(arg):
            if hasattr(arg, "data_ptr"):
                return arg.dtype
            if not isinstance(arg, int):
                return type(arg)
            if -(2**31) <= arg and arg <= 2**31 - 1:
                return "i32"
            if 2**63 <= arg and arg <= 2**64 - 1:
                return "u64"
            return "i64"

        spec_key = [spec_arg(_descriptor_cache_key(arg)) for arg in spec_args]
        dns_key = [dns_arg(_descriptor_cache_key(arg)) for arg in dns_args]
        const_key = [_descriptor_cache_key(arg) for arg in const_args]
        return tuple(spec_key + dns_key + const_key)

    def run(self, *args, **kwargs):
        grid = kwargs["grid"]
        if self._has_flagtune_tuner:
            self._apply_flagtune()

        # collect all the arguments
        spec_args = []  # specialize arguments
        dns_args = []  # do not specialize arguments
        const_args = []  # constexpr arguments
        k_args = OrderedDict()
        const_kwargs = {}
        param_names = list(self.signature.parameters.keys())
        for i, arg in enumerate(args):
            if i in self.specialize_indices:
                k_args[param_names[i]] = arg
                spec_args.append(arg)
            elif i in self.do_not_specialize_indices:
                k_args[param_names[i]] = arg
                dns_args.append(arg)
            else:
                const_kwargs[param_names[i]] = arg
                const_args.append(arg)
        for p in self.jit_function.params[len(args) :]:
            if p.name in kwargs:
                val = kwargs[p.name]
            elif p.default is inspect._empty:
                continue
            else:
                val = p.default

            if p.is_constexpr:
                const_kwargs[p.name] = val
                const_args.append(val)
            elif p.do_not_specialize:
                dns_args.append(val)
                k_args[p.name] = val
            else:
                spec_args.append(val)
                k_args[p.name] = val

        entry_key = self.key(spec_args, dns_args, const_args)
        device = torch_device_fn.current_device()
        cache = self.kernel_cache[device]
        while entry_key not in cache:
            with self.lock:
                if entry_key in cache:
                    break
                # Cache miss: Triton's own JITFunction.run compiles and launches.
                kernel = self.fn.run(*args, **kwargs)
                constexprs = {}
                tune_constexprs = {}
                heur_constexprs = {}
                launch_pre_hooks = []
                for p in self.jit_function.params:
                    if (
                        p.is_constexpr
                        and p.name not in constexprs
                        and (p.default is not inspect._empty)
                    ):
                        constexprs[p.name] = p.default
                cache[entry_key] = (
                    kernel,
                    constexprs,
                    tune_constexprs,
                    heur_constexprs,
                    tuple(launch_pre_hooks),
                )
            # Upstream returns here: JITFunction.run already launched the kernel.
            return kernel, constexprs
        (
            kernel,
            constexprs,
            tune_constexprs,
            heur_constexprs,
            launch_pre_hooks,
        ) = cache[entry_key]
        if callable(grid):
            meta = {**dict(zip(self.arg_names, args)), **kwargs, **constexprs}
            grid = grid(meta)
        grid = grid + (1, 1)
        if launch_pre_hooks:
            hook_nargs = {**dict(zip(self.arg_names, args)), **kwargs}
            for pre_hook, hook_kwargs in launch_pre_hooks:
                pre_hook({**hook_nargs, **hook_kwargs})
        # Triton 3.8: pass one positional slot per kernel parameter, constexpr
        # values included (upstream only does this for Triton 3.3-3.6).
        all_args = []
        missing_keys = []
        const_expr_map = {
            **constexprs,
            **tune_constexprs,
            **heur_constexprs,
            **const_kwargs,
        }
        for key in list(self.signature.parameters.keys()):
            if key in k_args:
                all_args.append(k_args[key])
            elif key in const_expr_map:
                all_args.append(const_expr_map[key])
            else:
                missing_keys.append(key)
        if missing_keys:
            raise RuntimeError(
                f"[libentry]: probably a bug, the following kernel params where not captured: {missing_keys}"
            )
        kernel[grid[0:3]](*all_args)
        return kernel, constexprs


# ---------------------------------------------------------------------------
# PointwiseDynamicFunction-equivalent orchestration for special_xlogy_
# ---------------------------------------------------------------------------
class _Config:
    # NVIDIA CodeGenConfig subset used by the call path.
    max_tile_size = _FG_MAX_TILE_SIZE
    max_grid_size = _FG_MAX_GRID_SIZE
    max_num_warps_per_cta = 32
    prefer_block_pointer = _FG_PREFER_BLOCK_POINTER
    prefer_1d_tile = _FG_PREFER_1D_TILE
    balance_grid = _FG_BALANCE_GRID


def _check_tensor_attributes(data_list, is_tensor_list):
    if len(data_list) != len(is_tensor_list):
        raise ValueError(
            "Error: The lists of inputs and is_tensor must have the same length."
        )
    for i, (data, is_tensor) in enumerate(zip(data_list, is_tensor_list)):
        actual_is_tensor = isinstance(data, torch.Tensor)
        if actual_is_tensor != is_tensor:
            raise ValueError(
                f"Element at index {i} is incorrect. Expected {is_tensor}, but got {actual_is_tensor}."
            )
    return True


def _render_wrapper_source(ndim: int) -> str:
    """Render the generated ``special_xlogy_func_wrapper_rank_{ndim}`` Python source.

    Byte-faithful transcription of ``WrapperGenerator.gen_*`` for the
    two-input/single-output in-place ``special_xlogy_func`` pointwise op
    (NVIDIA config: bptr, nd tile, not 1d tile, not balanced grid).
    """
    out = []
    out.append(
        f"def special_xlogy_func_wrapper_rank_{ndim}("
        "in0: Union[torch.Tensor, StridedBuffer], "
        "in1: Union[torch.Tensor, StridedBuffer], /, *, "
        "out0: Union[torch.Tensor, StridedBuffer]): "
    )
    out.append(
        '    """Generated wrapper function with Pointwise: StridedBuffer, StridedBuffer, StridedBuffer(a1!) -> StridedBuffer(a1!)"""'
    )
    out.append("    assert in0.shape == in1.shape == out0.shape, 'operand shapes mismatch'")
    out.append("    # task partitioning")
    out.append("    shape = out0.shape")
    out.append("    num_tasks = out0.numel()")
    out.append("    if num_tasks == 0:")
    out.append("        return out0")
    out.append("    tile_sizes = heuristics_for_tile_size(512, *shape)")
    out.append("    tile_size = math.prod(tile_sizes)")
    out.append(
        "    num_tiles = math.prod(triton.cdiv(size, tile_size) for size, tile_size in zip(shape, tile_sizes))"
    )
    out.append("    num_ctas = min(65536, num_tiles)")
    out.append("    tiles_per_cta = triton.cdiv(num_tiles, num_ctas)")
    out.append("    num_warps = heuristics_for_num_warps(tile_size)")
    out.append("    one_tile_per_cta = tiles_per_cta==1")
    out.append("    grid = (num_ctas, 1, 1)")
    out.append("    # kernel launch")
    out.append("    in0_strides = in0.stride()")
    if ndim >= 2:
        out.append("    in0_stride_order = stride_order(in0_strides)")
    else:
        out.append("    in0_stride_order = (0,)")
    out.append("    in1_strides = in1.stride()")
    if ndim >= 2:
        out.append("    in1_stride_order = stride_order(in1_strides)")
    else:
        out.append("    in1_stride_order = (0,)")
    out.append("    out0_strides = out0.stride()")
    if ndim >= 2:
        out.append("    out0_stride_order = stride_order(out0_strides)")
    else:
        out.append("    out0_stride_order = (0,)")
    out.append("    with torch_device_fn.device(in0.device.index):")
    out.append(f"        special_xlogy_func_kernel_rank_{ndim}[grid](")
    out.append("            in0, in1, out0,")
    if ndim > 0:
        out.append(
            "            "
            + ", ".join(f"in0_strides[{j}]" for j in range(ndim))
            + ", # stride for in0"
        )
        out.append(
            "            "
            + ", ".join(f"in0_stride_order[{j}]" for j in range(ndim))
            + ", # stride order for in0"
        )
        out.append(
            "            "
            + ", ".join(f"in1_strides[{j}]" for j in range(ndim))
            + ", # stride for in1"
        )
        out.append(
            "            "
            + ", ".join(f"in1_stride_order[{j}]" for j in range(ndim))
            + ", # stride order for in1"
        )
        out.append(
            "            "
            + ", ".join(f"out0_strides[{j}]" for j in range(ndim))
            + ", # stride for out0"
        )
        out.append(
            "            "
            + ", ".join(f"out0_stride_order[{j}]" for j in range(ndim))
            + ", # stride orderfor out0"
        )
        out.append(
            "            "
            + ", ".join(f"shape[{j}]" for j in range(ndim))
            + ", # task indexing space"
        )
        out.append("            num_tasks, # num tasks")
        out.append("            tiles_per_cta=tiles_per_cta, # tiles_per_cta")
        for j in range(ndim):
            out.append(f"            tile_size{j}=tile_sizes[{j}],")
        out.append("            one_tile_per_cta=one_tile_per_cta,")
    out.append("            num_warps=num_warps,")
    out.append("        )")
    out.append("    return out0")
    out.append("")
    return "\n".join(out)


_WRAPPERS = {}


def _get_wrapper(ndim: int, launcher):
    """Materialize the generated wrapper for rank ``ndim`` (pure Python, exec)."""
    wrapper = _WRAPPERS.get(ndim)
    if wrapper is not None:
        return wrapper
    src = _render_wrapper_source(ndim)
    ns = {
        "math": math,
        "triton": triton,
        "torch": torch,
        "Union": Union,
        "StridedBuffer": _StridedBuffer,
        "torch_device_fn": torch.cuda,  # FlagGems torch_device_fn for NVIDIA
        "heuristics_for_tile_size": _heuristics_for_tile_size,
        "heuristics_for_num_warps": _heuristics_for_num_warps,
        "stride_order": _stride_order,
        f"special_xlogy_func_kernel_rank_{ndim}": launcher,
    }
    exec(compile(src, f"<flag_gems_baseline_generated_wrapper_rank_{ndim}>", "exec"), ns)
    wrapper = ns[f"special_xlogy_func_wrapper_rank_{ndim}"]
    _WRAPPERS[ndim] = wrapper
    return wrapper


class _PointwiseDynamicSpecialXlogyInplace:
    """``pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")]) @ triton.jit
    def special_xlogy_func`` called with positionals ``(A, B)`` and
    ``out0=A``."""

    def __init__(self):
        self.config = _Config()
        self.overloads = {}
        self._capture_output_pool = {}
        self._is_tensor = [True, True]  # FunctionSchema for special_xlogy_func(x, y)

    # ---- FunctionSchema / ComplexStrategy shims ----
    @staticmethod
    def _is_complex_arg(a):
        return (isinstance(a, torch.Tensor) and a.is_complex()) or isinstance(a, complex)

    def _should_use_complex_path(self, args):
        # ComplexMode.NONE: upstream returns False without inspecting args.
        return False

    @staticmethod
    def _is_capturing():
        try:
            return torch.cuda.is_current_stream_capturing()
        except (RuntimeError, AttributeError):
            return False

    def _record_output_buffer(self, tensor):
        if self._is_capturing():
            return
        buf_key = (tuple(tensor.shape), tensor.dtype, str(tensor.device))
        self._capture_output_pool[buf_key] = [tensor]

    @staticmethod
    def use_fast_path(tensors):
        return _all_the_same_shape(tensors) and (
            _all_c_contiguous(tensors)
            or (
                _all_the_same_stride(tensors)
                and torch.ops.aten.is_non_overlapping_and_dense(tensors[0])
            )
        )

    def prepare_args(self, *args, _skip_tensor_check=False, **kwargs):
        # Transcribed from PointwiseDynamicFunction.prepare_args for the
        # two-tensor input / single in-place output case (out0 supplied, no
        # allocation, no scalar input).
        outputs_that_need_allocation = []
        out_tensors = []
        k = "out0"
        if k in kwargs and kwargs[k] is not None:
            out_tensors.append(kwargs[k])
        else:
            outputs_that_need_allocation.append(0)

        valid_out_keys = {"out0"}
        kwargs = {k: v for k, v in kwargs.items() if k in valid_out_keys}
        if not _skip_tensor_check and self._is_tensor is not None:
            if not _check_tensor_attributes(args, (self._is_tensor)):
                raise ValueError(
                    "Input arguments must be passed by position, and the corresponding dtype must be specified."
                )
        in_tensors = [item for i, item in enumerate(args) if self._is_tensor[i]]

        # output dtype promotions (none when out0 is supplied)
        outputs_dtypes_for_allocation = []
        for i in outputs_that_need_allocation:
            outputs_dtypes_for_allocation.append(None)

        tensors = out_tensors + in_tensors
        if tensors[0].numel() > _FG_INT32_MAX:
            # Upstream sets self.config.prefer_block_pointer = False here and
            # generates a non-block-pointer kernel; that codegen is not
            # transcribed (outside the frozen special_xlogy_ contract).
            raise NotImplementedError(
                "FlagGems would flip prefer_block_pointer off above INT32_MAX elements; "
                "non-block-pointer codegen is not transcribed"
            )
        if self.use_fast_path(tensors):  # dimension collapse & use physical ordering
            task_shape = (tensors[0].numel(),)
            strides = (1,)
            ndim = 1
            args = tuple(
                (
                    _StridedBuffer(item, task_shape, strides)
                    if self._is_tensor[i]
                    else item
                )
                for i, item in enumerate(args)
            )
            kwargs = {
                k: _StridedBuffer(item, task_shape, strides)
                for k, item in kwargs.items()
            }
        else:
            shapes = tuple(item.shape for item in in_tensors)
            task_shape = _broadcast_shapes(shapes)
            if out_tensors:
                for index, item in enumerate(out_tensors):
                    if list(item.shape) != list(task_shape):
                        raise RuntimeError(
                            f"out tensor at index {index} shape is invalid, should be {task_shape} but is {item.shape}!"
                        )
            ndim = len(task_shape)
            for item in tensors:
                if item.shape == task_shape:
                    allocated_outputs = []
                    break
            else:  # nobreak
                allocated_outputs = []
            args = tuple(
                (
                    _StridedBuffer(
                        item,
                        task_shape,
                        _broadcasted_stride(item.shape, item.stride(), task_shape),
                    )
                    if self._is_tensor[i]
                    else item
                )
                for i, item in enumerate(args)
            )
            kwargs = {
                k: _StridedBuffer(
                    item,
                    task_shape,
                    _broadcasted_stride(item.shape, item.stride(), task_shape),
                )
                for k, item in kwargs.items()
            }
        return (ndim, args, kwargs)

    def _unwrap(self, tensors):
        return tensors.unwrap()

    def instantiate(self, ndim):
        key = f"{ndim}_{self.config.prefer_block_pointer}_{self.config.balance_grid}"
        if key in self.overloads:
            return self.overloads[key]
        kernel = _LibEntryLauncher(_get_rank_kernel(ndim))
        wrapper = _get_wrapper(ndim, kernel)
        self.overloads[key] = wrapper
        return wrapper

    def __call__(self, *args, **kwargs):
        if self._should_use_complex_path(args):
            raise NotImplementedError("complex path unused by special_xlogy_")
        return self._call_real_impl(*args, **kwargs)

    def _call_real_impl(self, *args, **kwargs):
        ndim, args, kwargs = self.prepare_args(*args, **kwargs)
        overload = self.instantiate(ndim)
        out = overload(*args, **kwargs)
        if not self._is_capturing():
            results = out if isinstance(out, (tuple, list)) else (out,)
            for t in results:
                if isinstance(t, torch.Tensor):
                    self._record_output_buffer(t)
        return self._unwrap(out)


_SPECIAL_XLOGY_INPLACE = _PointwiseDynamicSpecialXlogyInplace()


def flag_gems_run(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """FlagGems 28edd388 ``special_xlogy_`` full call: in-place, returns ``A``.

    Faithful self-contained transcription of
    ``flag_gems.ops.special_xlogy.special_xlogy_(A, B)`` ->
    ``special_xlogy_func(A, B, out0=A)``.
    """
    if not isinstance(A, torch.Tensor) or not isinstance(B, torch.Tensor):
        raise ValueError("special_xlogy_ baseline expects tensor A and tensor B")
    return _SPECIAL_XLOGY_INPLACE(A, B, out0=A)
