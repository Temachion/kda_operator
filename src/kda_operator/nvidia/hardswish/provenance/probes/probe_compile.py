#!/usr/bin/env python3
"""Informational torch.compile probe for F.hardswish on RTX 5090.

torch.compile is NOT a pinned baseline: it is a shape-specialized graph-compiled
path, not a vendor cuDNN/CUDA primitive.  This probe records its compile time,
full-call timing vs native F.hardswish, and the generated inductor kernel name.
"""
import json, math, statistics, sys, time
import torch
import torch.nn.functional as F

DEV = "cuda"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hardswish_probe/torch_compile_probe.json"

CASES = [
    ([1024], "float16"),
    ([1048576], "float16"),
    ([4096, 4096], "float16"),
    ([4096, 4096], "float32"),
]
ROUNDS = 9


def timing_iters(numel):
    if numel <= 1024:
        return 1000
    if numel <= 65536:
        return 500
    if numel <= 1048576:
        return 100
    return 30


def make_input(shape, dtype, seed=1731):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=gen).to(device=DEV, dtype=getattr(torch, dtype))


def bits(t):
    if t.dtype in (torch.float16, torch.bfloat16):
        return t.view(torch.int16)
    return t.view(torch.int32)


def profile_kernel(fn, x, reps=3):
    for _ in range(2):
        fn(x)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn(x)
        torch.cuda.synchronize()
    evs = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    names = []
    for e in evs:
        if e.name not in names:
            names.append(e.name)
    return names, len(evs)


def measure_pair(native_fn, compiled_fn, x, iters, rounds=ROUNDS, warmup_ms=100):
    fns = {"native_functional": native_fn, "torch_compile": compiled_fn}
    names = list(fns)
    for n in names:
        for _ in range(5):
            fns[n](x)
    torch.cuda.synchronize()
    for n in names:
        deadline = time.perf_counter() + warmup_ms / 1000.0
        while time.perf_counter() < deadline:
            fns[n](x)
    torch.cuda.synchronize()
    stream = torch.cuda.current_stream()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    ev = {n: [] for n in names}
    host = {n: [] for n in names}
    for r in range(rounds):
        order = names[r % 2:] + names[:r % 2]
        for n in order:
            fn = fns[n]
            start.record(stream)
            for _ in range(iters):
                fn(x)
            end.record(stream)
            end.synchronize()
            ev[n].append(start.elapsed_time(end) * 1000.0 / iters)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn(x)
            t1 = time.perf_counter()
            torch.cuda.synchronize()
            host[n].append((t1 - t0) * 1e6 / iters)
    def stat(vals):
        s = sorted(vals)
        return {"median_us": round(statistics.median(s), 3), "min_us": round(s[0], 3),
                "max_us": round(s[-1], 3), "samples_us": [round(v, 3) for v in vals]}
    return {
        "iters": iters, "rounds": rounds, "warmup_ms": warmup_ms,
        "cuda_event_batched_us": {n: stat(ev[n]) for n in names},
        "host_loop_us": {n: stat(host[n]) for n in names},
    }


def main():
    torch.backends.cudnn.benchmark = False
    torch.cuda.init()
    print("torch", torch.__version__, "cuda", torch.version.cuda, "triton", torch.version.inductor if hasattr(torch.version, 'inductor') else 'n/a', flush=True)
    results = []
    for shape, dtype in CASES:
        x = make_input(shape, dtype)
        numel = math.prod(shape)
        iters = timing_iters(numel)
        native_fn = F.hardswish
        t0 = time.perf_counter()
        compiled_fn = torch.compile(F.hardswish)
        # trigger compilation + first execution
        out_c = compiled_fn(x)
        torch.cuda.synchronize()
        compile_first_call_s = time.perf_counter() - t0
        # second call should be cached/compiled
        out_c2 = compiled_fn(x)
        torch.cuda.synchronize()
        out_n = native_fn(x)
        torch.cuda.synchronize()
        diff = (out_c.float() - out_n.float()).abs()
        max_abs = float(diff.max().item()) if diff.numel() else 0.0
        bit_eq = bool(torch.equal(bits(out_c), bits(out_n)))
        exposed = {
            "shape": shape, "dtype": dtype, "numel": numel,
            "compile_first_call_s": round(compile_first_call_s, 3),
            "bit_identical_to_native": bit_eq,
            "max_abs_diff_vs_native": max_abs,
        }
        print("COMPILED", json.dumps(exposed), flush=True)

        # inductor kernel name(s) for the compiled call
        c_names, c_nev = profile_kernel(compiled_fn, x)
        n_names, n_nev = profile_kernel(native_fn, x)
        print("KERNELS compile:", c_names, flush=True)
        print("KERNELS native:", n_names, flush=True)

        m = measure_pair(native_fn, compiled_fn, x, iters)
        nat = m["cuda_event_batched_us"]["native_functional"]["median_us"]
        cmp_ = m["cuda_event_batched_us"]["torch_compile"]["median_us"]
        nat_h = m["host_loop_us"]["native_functional"]["median_us"]
        cmp_h = m["host_loop_us"]["torch_compile"]["median_us"]
        exposed.update({
            "timing": m,
            "event_ratio_compile_over_native": round(cmp_ / nat, 3),
            "event_delta_us": round(cmp_ - nat, 3),
            "host_ratio_compile_over_native": round(cmp_h / nat_h, 3),
            "host_delta_us": round(cmp_h - nat_h, 3),
            "inductor_kernel_names": c_names,
            "inductor_kernel_event_count": c_nev,
            "native_kernel_names": n_names,
            "native_kernel_event_count": n_nev,
        })
        print(f"PAIR {shape} {dtype}: native_event={nat}us compile_event={cmp_}us "
              f"ratio={exposed['event_ratio_compile_over_native']} delta={exposed['event_delta_us']}us | "
              f"native_host={nat_h}us compile_host={cmp_h}us ratio={exposed['host_ratio_compile_over_native']}", flush=True)
        results.append(exposed)
        del x, out_c, out_c2, out_n, compiled_fn

    payload = {
        "probe": "torch_compile_probe",
        "informational_only": True,
        "why_not_pinned": (
            "torch.compile(F.hardswish) is a shape-specialized graph-compiled path generated by "
            "TorchInductor, not a vendor cuDNN/CUDA primitive. It incurs Python guard/dispatch "
            "overhead on small/medium shapes (much slower than the ~8-9us native ATen full call) "
            "and its Inductor Triton kernel is a compiler artifact, not a pinned vendor baseline; "
            "only a noisy large-fp32 case was ~4% faster in one probe, which does not justify a "
            "non-primitive baseline. It is therefore informational and excluded from baseline.py's "
            "baseline pool."
        ),
        "method": {
            "device": DEV,
            "cases": CASES,
            "timing_primary": "cuda_event_batched_us (evaluator convention: batched CUDA events / iters, 9 rounds, median, rotated order)",
            "timing_secondary": "host_loop_us (perf_counter around iters-call CPU loop, median of 9 rounds)",
            "iters_by_case": {f"{'x'.join(map(str, s))}:{d}": timing_iters(math.prod(s)) for s, d in CASES},
        },
        "info": {
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0),
            "inductor_backend": "inductor (default)",
        },
        "cases": results,
    }
    with open(OUT, "w") as f:
        f.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print("WROTE", OUT, flush=True)


if __name__ == "__main__":
    main()
