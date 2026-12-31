#!/usr/bin/env python3
"""Native ATen hardswish dispatch + full-call timing probe (RTX 5090).

Timing follows the trusted evaluator's convention (eval.py interleaved_timing):
batched CUDA-event elapsed / iters, 9 rounds, median across rounds, with the
entry order rotated per round.  A secondary host perf_counter measurement is
recorded for reference only.
"""
import json, math, os, statistics, sys, time
import torch
import torch.nn.functional as F

DEV = "cuda"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hardswish_probe/native_entries_probe.json"
STATS_OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/hardswish_probe/native_probe_raw.json"

SHAPES = [[1024], [65536], [1048576], [4096, 4096]]
DTYPES = ["float16", "bfloat16", "float32"]

MODULE = torch.nn.Hardswish()

ENTRIES = {
    "native_functional": ("F.hardswish(x)", lambda x: F.hardswish(x)),
    "native_c_nn": ("torch._C._nn.hardswish(x)", lambda x: torch._C._nn.hardswish(x)),
    "native_aten": ("torch.ops.aten.hardswish(x)", lambda x: torch.ops.aten.hardswish(x)),
    "native_nn_module": ("torch.nn.Hardswish()(x)", lambda x: MODULE(x)),
    "native_aten_out": ("torch.ops.aten.hardswish.out(x, out=empty_like(x))",
                        lambda x: torch.ops.aten.hardswish.out(x, out=torch.empty_like(x))),
}
POOL = ["native_functional", "native_c_nn", "native_aten"]
CONTROLS = ["native_nn_module", "native_aten_out"]
ROUNDS = 9
WARMUP_MS = 100


def timing_iters(numel):
    """Same per-case batched iteration counts as eval.py::_timing_iters."""
    if numel <= 1024:
        return 1000
    if numel <= 65536:
        return 500
    if numel <= 1048576:
        return 100
    return 30


def shape_key(shape):
    return "x".join(str(s) for s in shape)


def make_input(shape, dtype, seed=1729, special=False):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=gen).to(device=DEV, dtype=getattr(torch, dtype))
    if special and x.numel() >= 7:
        edge = [0.0, -0.0, float("nan"), float("inf"), float("-inf"), -1.0, 1.0]
        x.flatten()[:7] = torch.tensor(edge, dtype=x.dtype, device=DEV)
    return x


def measure_interleaved(entries, x, iters, rounds=ROUNDS, warmup_ms=WARMUP_MS):
    """Interleaved rotated batched CUDA-event timing, matching eval.py.

    entries: ordered dict name -> fn(x).  Within each round the entry order is
    rotated so no implementation is systematically favoured by order or clock
    drift.  Primary metric is batched CUDA-event elapsed / iters (evaluator
    convention); secondary host perf_counter loop is informational.
    """
    names = list(entries)
    # warmup: fixed calls, then equal wall time per entry
    for name in names:
        for _ in range(5):
            entries[name](x)
    torch.cuda.synchronize()
    for name in names:
        deadline = time.perf_counter() + warmup_ms / 1000.0
        while time.perf_counter() < deadline:
            entries[name](x)
    torch.cuda.synchronize()
    stream = torch.cuda.current_stream()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    ev = {name: [] for name in names}
    host = {name: [] for name in names}
    for round_index in range(rounds):
        shift = round_index % len(names)
        order = names[shift:] + names[:shift]
        for name in order:
            fn = entries[name]
            start.record(stream)
            for _ in range(iters):
                fn(x)
            end.record(stream)
            end.synchronize()
            ev[name].append(start.elapsed_time(end) * 1000.0 / iters)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn(x)
            t1 = time.perf_counter()
            torch.cuda.synchronize()
            host[name].append((t1 - t0) * 1e6 / iters)
    def stat(vals):
        s = sorted(vals)
        return {
            "median_us": round(statistics.median(s), 3),
            "min_us": round(s[0], 3),
            "max_us": round(s[-1], 3),
            "samples_us": [round(v, 3) for v in vals],
        }
    return {
        "iters": iters,
        "rounds": rounds,
        "warmup_ms": warmup_ms,
        "order_rotation": "round_index % n_entries",
        "cuda_event_batched_us": {name: stat(ev[name]) for name in names},
        "host_loop_us": {name: stat(host[name]) for name in names},
    }


def profile_entry(fn, x, tag, reps=3):
    for _ in range(2):
        fn(x)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn(x)
        torch.cuda.synchronize()
    cuda_events = [e for e in prof.events()
                   if e.device_type == torch.autograd.DeviceType.CUDA]
    names = [e.name for e in cuda_events]
    uniq = []
    for n in names:
        if n not in uniq:
            uniq.append(n)
    return {
        "tag": tag,
        "input": {"shape": list(x.shape), "dtype": str(x.dtype)},
        "num_cuda_kernel_events": len(cuda_events),
        "cuda_kernel_names": uniq,
        "all_events_same_kernel": len(set(names)) == 1 and len(names) > 0,
    }


def bits(t):
    if t.dtype in (torch.float16, torch.bfloat16):
        return t.view(torch.int16)
    return t.view(torch.int32)


def main():
    torch.backends.cudnn.benchmark = False
    torch.cuda.init()
    info = {
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0),
        "device_capability": list(torch.cuda.get_device_capability(0)),
        "python": sys.version.split()[0],
    }
    print("INFO", json.dumps(info), flush=True)

    # ---------------- dispatch / kernel-name capture -----------------------
    dispatch = []
    for shape, dtype in [([1024], "float16"), ([1048576], "float16"),
                         ([4096, 4096], "float16"), ([4096, 4096], "float32")]:
        x = make_input(shape, dtype, special=False)
        for key, (label, fn) in ENTRIES.items():
            d = profile_entry(fn, x, f"{key}:{shape_key(shape)}:{dtype}")
            d["entry"] = key
            d["expr"] = label
            dispatch.append(d)
            print(f"DISPATCH {key} {shape_key(shape)} {dtype}: {d['cuda_kernel_names']}", flush=True)
        del x
    # note: kernel names are dtype-specific template instantiations (c10::Half vs float)

    # bit-identity between entries (incl. NaN/-0/inf bit patterns)
    identity = []
    for shape in ([1024], [65536], [1048576], [4096, 4096]):
        for dtype in DTYPES:
            for special in (False, True):
                x = make_input(shape, dtype, seed=1729, special=special)
                a = F.hardswish(x)
                b = torch.ops.aten.hardswish(x)
                c = torch._C._nn.hardswish(x)
                d = MODULE(x)
                e = torch.ops.aten.hardswish.out(x, out=torch.empty_like(x))
                ta = bits(a)
                identity.append({
                    "shape": shape, "dtype": dtype, "special": special,
                    "bit_identical_functional_vs_aten": bool(torch.equal(ta, bits(b))),
                    "bit_identical_functional_vs_c_nn": bool(torch.equal(ta, bits(c))),
                    "bit_identical_functional_vs_nn_module": bool(torch.equal(ta, bits(d))),
                    "bit_identical_functional_vs_aten_out": bool(torch.equal(ta, bits(e))),
                })
                del x, a, b, c, d, e
    print("IDENTITY all_equal:", all(all(r[k] for k in r if k.startswith("bit_identical"))
                                    for r in identity), flush=True)

    # ---------------- full-call timings -----------------------------------
    timings = {}
    for shape in SHAPES:
        sk = shape_key(shape)
        numel = math.prod(shape)
        iters = timing_iters(numel)
        timings[sk] = {"shape": shape, "numel": numel, "iters": iters}
        for dtype in DTYPES:
            x = make_input(shape, dtype, seed=1730, special=False)
            fns = {key: (lambda x, fn=fn: fn(x)) for key, (label, fn) in ENTRIES.items()}
            r = measure_interleaved(fns, x, iters)
            cell = {}
            for key in ENTRIES:
                label = ENTRIES[key][0]
                cell[key] = {
                    "expr": label,
                    "in_baseline_pool": key in POOL,
                    "iters": r["iters"],
                    "rounds": r["rounds"],
                    "cuda_event_batched_us": r["cuda_event_batched_us"][key],
                    "host_loop_us": r["host_loop_us"][key],
                }
                print(f"TIME {sk} {dtype} {key}: event_median={cell[key]['cuda_event_batched_us']['median_us']}us "
                      f"event_min={cell[key]['cuda_event_batched_us']['min_us']}us "
                      f"host_median={cell[key]['host_loop_us']['median_us']}us", flush=True)
            pool_med = {k: cell[k]["cuda_event_batched_us"]["median_us"] for k in POOL}
            pool_min = {k: cell[k]["cuda_event_batched_us"]["min_us"] for k in POOL}
            cell["_winner_median"] = min(pool_med, key=pool_med.get)
            cell["_winner_min"] = min(pool_min, key=pool_min.get)
            cell["_pool_median_us"] = pool_med
            cell["_pool_min_us"] = pool_min
            timings[sk][dtype] = cell
            del x
    print("DONE", flush=True)

    payload = {
        "probe": "native_entries_probe",
        "info": info,
        "method": {
            "device": DEV,
            "shapes": SHAPES,
            "dtypes": DTYPES,
            "entries": {k: v[0] for k, v in ENTRIES.items()},
            "baseline_pool_entries": POOL,
            "control_only_entries": CONTROLS,
            "timing_primary": (
                "cuda_event_batched_us: batched CUDA-event elapsed / iters over 9 rounds, "
                "median across rounds; same convention as eval.py interleaved_timing "
                "(iters = 1000/500/100/30 for <=1024, <=65536, <=1048576, >1048576 elements)."
            ),
            "timing_secondary": (
                "host_loop_us: perf_counter around an iters-call CPU loop (CUDA dispatch + "
                "launch, one synchronize after the loop), median of 9 rounds; informational."
            ),
            "warmup_ms": WARMUP_MS,
            "rounds": ROUNDS,
            "iters_by_shape": {shape_key(s): timing_iters(math.prod(s)) for s in SHAPES},
            "order_rotation": "entry order rotated each round (round_index % n_entries), like eval.py",
            "note": ("probe timings are informational only; final baseline minima come from the "
                     "trusted evaluator, not this probe. Small (<1us) native entry ordering is "
                     "near measurement noise; see _winner_* variability across shapes/dtypes."),
        },
        "torch_compile_probe": "see torch.compile probe (informational only; not pinned in baseline pool)",
        "dispatch_kernel_names": dispatch,
        "bit_identity": {
            "all_bit_identical": all(all(r[k] for k in r if k.startswith("bit_identical")) for r in identity),
            "cases": identity,
        },
        "timings": timings,
    }
    with open(STATS_OUT, "w") as f:
        f.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print("WROTE", STATS_OUT, flush=True)


if __name__ == "__main__":
    main()
