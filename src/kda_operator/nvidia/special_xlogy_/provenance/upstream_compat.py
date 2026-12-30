"""Audit-only, in-memory minimal compatibility shims to run upstream FlagGems
commit 28edd388faff9e982e7fbb3a196e54a2eda30e59 on Triton 3.8 (RTX 5090).

Used to generate the pinned ``special_xlogy_`` snapshots in this directory
(``generated_special_xlogy_rank{1,2,3}_bptr_t512.*.py``) and for diagnostics of
the real upstream package; the production baseline adapter
(``flag_gems_baseline.py``) is self-contained and does not import FlagGems.

Two independent upstream/Triton-3.8 incompatibilities are patched here; neither
touches the FlagGems checkout, the task tree, or torch dispatch:

1. Generated block-pointer kernel store line:
     `out0_bptr.type.element_ty` -> `out0_ptr.type.element_ty`
   (Triton 3.8 block pointers have an `_aggregate_type` with no `.element_ty`;
   the load side of the same generated kernel already used
   `in0_ptr.type.element_ty`, so this is the same workaround on the store side.)

2. LibEntry cached-launch fast path (`libentry.py` line ~1626):
   upstream passes only non-constexpr args (`*k_args.values()`) to the compiled
   Triton 3.8 kernel, while the Triton 3.8 C launcher expects one positional
   value per kernel parameter (constexpr slots included).  The upstream
   version guard only special-cased Triton 3.3-3.6, so 3.8 hits the broken
   branch.  The shim records constexpr values in `const_kwargs` and passes all
   parameters in declaration order.
"""
import inspect
import textwrap

PATCH_LOG = []


def patch_run_source(src: str) -> str:
    """Return the dedented `LibEntry.run` source with the Triton 3.8 arg fix."""
    src = textwrap.dedent(src)
    old_init = "    k_args = OrderedDict()\n"
    new_init = "    k_args = OrderedDict()\n    const_kwargs = {}\n"
    assert src.count(old_init) == 1, "libentry run structure changed (init)"
    src = src.replace(old_init, new_init)

    old_pos = """            if major_version == 3 and 3 <= minor_version <= 6:
                k_args[param_names[i]] = arg
            const_args.append(arg)
"""
    new_pos = """            if major_version == 3 and 3 <= minor_version <= 6:
                k_args[param_names[i]] = arg
            const_kwargs[param_names[i]] = arg
            const_args.append(arg)
"""
    assert src.count(old_pos) == 1, "libentry run structure changed (positional constexpr)"
    src = src.replace(old_pos, new_pos)

    old_kw = """        if p.is_constexpr:
            const_args.append(val)
"""
    new_kw = """        if p.is_constexpr:
            const_kwargs[p.name] = val
            const_args.append(val)
"""
    assert src.count(old_kw) == 1, "libentry run structure changed (kw constexpr)"
    src = src.replace(old_kw, new_kw)

    start = src.index("    if major_version == 3 and 3 <= minor_version <= 6:\n        all_args = []")
    end_marker = "    return kernel, constexprs\n"
    end = src.index(end_marker, start)
    old_launch = src[start:end]
    new_launch = """    all_args = []
    missing_keys = []
    const_expr_map = {**constexprs, **tune_constexprs, **heur_constexprs, **const_kwargs}
    for key in list(self.signature.parameters.keys()):
        if key in k_args:
            all_args.append(k_args[key])
        elif key in const_expr_map:
            all_args.append(const_expr_map[key])
        else:
            missing_keys.append(key)
    if missing_keys:
        raise RuntimeError(f"[libentry]: probably a bug, the following kernel params where not captured: {missing_keys}")
    kernel[grid[0:3]](*all_args)
"""
    src = src.replace(old_launch, new_launch)
    return src


def apply_generated_code_fix():
    """Patch FlagGems KernelGenerator so the generated store line uses the pointer dtype."""
    import importlib
    pwd = importlib.import_module("flag_gems.utils.pointwise_dynamic")
    if getattr(pwd.KernelGenerator, "_triton38_patched", False):
        return
    orig = pwd.KernelGenerator.gen_body_one_tile_per_cta_with_bptr

    def _fixed(self, code):
        orig(self, code)
        replaced = 0
        for i in range(len(code._lines) - 1, -1, -1):
            line = code._lines[i]
            if "_bptr.type.element_ty" in line and line.lstrip().startswith("tl.store("):
                code._lines[i] = line.replace("_bptr.type.element_ty", "_ptr.type.element_ty")
                replaced += 1
        PATCH_LOG.append(f"element_ty store lines fixed in codegen: {replaced}")

    pwd.KernelGenerator.gen_body_one_tile_per_cta_with_bptr = _fixed
    pwd.KernelGenerator._triton38_patched = True


def apply_libentry_fix():
    """Patch LibEntry.run for Triton 3.8 cached-launch argument passing."""
    import importlib
    le = importlib.import_module("flag_gems.utils.libentry")
    if getattr(le.LibEntry, "_triton38_patched", False):
        return
    src = patch_run_source(inspect.getsource(le.LibEntry.run))
    ns = dict(le.__dict__)
    exec(compile(src, "<libentry_run_triton38_patched>", "exec"), ns)
    le.LibEntry.run = ns["run"]
    le.LibEntry._triton38_patched = True
    PATCH_LOG.append("libentry cached-launch args fixed for Triton 3.8")


def apply_all():
    apply_generated_code_fix()
    apply_libentry_fix()
