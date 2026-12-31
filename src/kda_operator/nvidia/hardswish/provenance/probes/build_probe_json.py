#!/usr/bin/env python3
import hashlib, json, math, os, re, statistics, sys
from pathlib import Path
from datetime import datetime, timezone

T = Path("/home/songpl/orca/projects/kda/tasks/hardswish_rtx5090")
P = T / "provenance"
RAW = Path("/tmp/hardswish_probe")

native = json.loads((RAW / "native_probe_raw.json").read_text())
comp_runs = [json.loads((RAW / f"torch_compile_probe{'' if i==1 else f'_run{i}'}.json").read_text())
             for i in (1, 2, 3)]
ncu_facts = json.loads((P / "ncu-probe/facts.json").read_text())
ncu_stdout = (P / "probes/ncu_triage_stdout.txt").read_text()

# --- torch.compile aggregate across 3 runs ---
cases = []
for idx, case in enumerate(comp_runs[0]["cases"]):
    key = (tuple(case["shape"]), case["dtype"])
    per = [r["cases"][idx] for r in comp_runs]
    assert all((tuple(c["shape"]), c["dtype"]) == key for c in per)
    nat = [c["timing"]["cuda_event_batched_us"]["native_functional"]["median_us"] for c in per]
    cmp_ = [c["timing"]["cuda_event_batched_us"]["torch_compile"]["median_us"] for c in per]
    nat_h = [c["timing"]["host_loop_us"]["native_functional"]["median_us"] for c in per]
    cmp_h = [c["timing"]["host_loop_us"]["torch_compile"]["median_us"] for c in per]
    ratios = [c / n for c, n in zip(cmp_, nat)]
    deltas = [c - n for c, n in zip(cmp_, nat)]
    cases.append({
        "shape": list(key[0]),
        "dtype": key[1],
        "numel": case["numel"],
        "iters": case["timing"]["iters"],
        "bit_identical_to_native": all(c["bit_identical_to_native"] for c in per),
        "max_abs_diff_vs_native": max(c["max_abs_diff_vs_native"] for c in per),
        "inductor_kernel_names": per[0]["inductor_kernel_names"],
        "native_kernel_names": per[0]["native_kernel_names"],
        "compile_first_call_s": [c["compile_first_call_s"] for c in per],
        "native_cuda_event_median_us": [round(v, 3) for v in nat],
        "compile_cuda_event_median_us": [round(v, 3) for v in cmp_],
        "compile_over_native_event_ratio": [round(v, 3) for v in ratios],
        "compile_minus_native_event_us": [round(v, 3) for v in deltas],
        "native_host_loop_median_us": [round(v, 3) for v in nat_h],
        "compile_host_loop_median_us": [round(v, 3) for v in cmp_h],
        "summary_event": {
            "native_median_us": round(statistics.median(nat), 3),
            "compile_median_us": round(statistics.median(cmp_), 3),
            "ratio_median": round(statistics.median(ratios), 3),
            "ratio_min": round(min(ratios), 3),
            "ratio_max": round(max(ratios), 3),
            "delta_median_us": round(statistics.median(deltas), 3),
        },
    })

compile_probe = {
    "informational_only": True,
    "pinned_in_baseline_pool": False,
    "why_not_pinned": comp_runs[0]["why_not_pinned"],
    "method": comp_runs[0]["method"],
    "runs": 3,
    "run_interpretation": (
        "Three independent interleaved runs. compile_first_call_s for the first case (1024 fp16) "
        "includes cold TorchInductor compilation (~2.3 s); later cases were compiled after the "
        "Inductor/Triton disk cache was warm (~0.06-0.2 s). On a cold cache every new shape "
        "pays a similar seconds-scale compile cost. bit_identical_to_native was True and "
        "max_abs_diff_vs_native == 0.0 in all 12 case/runs for the inductor Triton kernel."
    ),
    "cases": cases,
}

# --- ncu summary ---
m = re.search(r"^kernel:\s*(.+)$", ncu_stdout, re.M)
captured_kernel = m.group(1).strip() if m else None
m2 = re.search(r"^duration_ms:\s*([0-9.]+)$", ncu_stdout, re.M)
captured_duration_ms = float(m2.group(1)) if m2 else ncu_facts["duration"]["ncu"]
ncu = {
    "ncu_version": "2026.3.1.0 (build 38829034) (public-release)",
    "ncu_path": "/usr/local/NVIDIA-Nsight-Compute-2026.3/ncu",
    "list_chips_contains_gb202": True,
    "list_chips_contains_gb20b": True,
    "list_chips": "ad102, ad103, ad104, ad106, ad107, ga100, ga102, ga103, ga104, ga106, ga107, ga10b, gb100, gb102, gb10b, gb110, gb112, gb202, gb203, gb205, gb206, gb207, gb20b, gb20c, gh100, gr100, tu102, tu104, tu106, tu116, tu117",
    "stale_ncu_path": "/usr/local/cuda-12.4/bin/ncu",
    "stale_ncu_version": "2024.1.0.0 (build 33681293) (public-release)",
    "stale_ncu_list_chips_lacks_gb202_gb20b": True,
    "stale_ncu_attempt_error": "==ERROR== Profiling is not supported on device 0. To find out supported GPUs refer --list-chips option.",
    "triage_script_path": "/home/songpl/.dsh/profiles/web/node_modules/hgkda-kernel-design/skills/kernel-design/scripts/ncu_triage.py",
    "triage_invocation": (
        "<device_python> <skill>/scripts/ncu_triage.py --driver <driver.py> "
        "--kernel 'regex:vectorized_elementwise_kernel' --python <device_python> "
        "--ncu /usr/local/NVIDIA-Nsight-Compute-2026.3/ncu --out <provenance>/ncu-probe "
        "[--distribution <distribution root from kda_doctor>] [--nsys-ms <ms>]"
    ),
    "triage_defaults": {
        "clock_control": "none",
        "cache_control": "none",
        "launch_count": "1",
        "clock_cache_note": "uncontrolled GPU caches/clocks (ncu warns results may be inconsistent); settings identical for comparing candidates",
        "metric_set": "16 metrics in ncu_triage.py METRICS (gpu__time_duration.sum, throughputs, occupancy, issue, sectors, L2 hit, bytes/sector)",
        "router": "optional --distribution calls python -m hgkda triage --facts facts.json --output triage.json",
    },
    "one_launch_capture": {
        "driver": "provenance/probes/ncu_driver.py",
        "driver_input": {"shape": [4096, 4096], "dtype": "float16"},
        "kernel_filter": "regex:vectorized_elementwise_kernel (ncu sees the base kernel name; 'hardswish' is not in ncu's kernel-name list, so regex:hardswish matched no kernels)",
        "captured_kernel_name": captured_kernel,
        "captured_kernel_duration_ms": captured_duration_ms,
        "captured_facts": ncu_facts,
        "note": "ncu replay duration is a profiled kernel duration, not operator full-call latency; formal latency comes from the evaluator.",
    },
    "evidence_files": ["provenance/ncu-probe/facts.json", "provenance/ncu-probe/ncu.csv",
                       "provenance/ncu-probe/ncu.log", "provenance/probes/ncu_versions.txt",
                       "provenance/probes/ncu_triage_stdout.txt", "provenance/probes/ncu_stale_attempt.log"],
}

# --- cudnn summary ---
cudnn = {
    "version_int": 92400,
    "version_str": "9.24.0.43 (nvidia-cudnn-cu13==9.24.0.43)",
    "headers_dir": "/home/songpl/profiling-survey-experiments/NVIDIA-SOFTMAX-NSYS-NCU-20261106/.venv/lib/python3.10/site-packages/nvidia/cudnn/include",
    "libs_dir": "/home/songpl/profiling-survey-experiments/NVIDIA-SOFTMAX-NSYS-NCU-20261106/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib",
    "loaded_by_torch": [
        "/home/songpl/profiling-survey-experiments/NVIDIA-SOFTMAX-NSYS-NCU-20261106/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib/libcudnn_graph.so.9",
        "/home/songpl/profiling-survey-experiments/NVIDIA-SOFTMAX-NSYS-NCU-20261106/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib/libcudnn.so.9",
    ],
    "activation_modes_in_cudnn_graph_h": {
        "CUDNN_ACTIVATION_SIGMOID": 0, "CUDNN_ACTIVATION_RELU": 1, "CUDNN_ACTIVATION_TANH": 2,
        "CUDNN_ACTIVATION_CLIPPED_RELU": 3, "CUDNN_ACTIVATION_ELU": 4,
        "CUDNN_ACTIVATION_IDENTITY": 5, "CUDNN_ACTIVATION_SWISH": 6,
    },
    "public_header_hardswish_matches": 0,
    "pointwise_modes_no_hardswish": True,
    "exported_hardswish_symbols": 0,
    "python_cudnn_modules_installed": {"cudnn": False, "cudnn_frontend": False},
    "torch_c_cudnn_bindings": {
        "torch._C._cudnn": ["RNNMode", "getCompileVersion", "getRuntimeVersion", "getVersionInt", "is_cuda"],
        "torch._C cudnn attrs": [
            "_can_use_cudnn_attention", "_cuda_get_cudnn_benchmark_limit",
            "_cuda_set_cudnn_benchmark_limit", "_cudnn", "_cudnn_clear_dropout_state",
            "_cudnn_set_conv_benchmark_empty_cache", "_get_cudnn_allow_tf32",
            "_get_cudnn_batch_norm_reserve_space_size", "_get_cudnn_benchmark",
            "_get_cudnn_depthwise_kernel", "_get_cudnn_deterministic", "_get_cudnn_enabled",
            "_get_cudnn_sdp_enabled", "_has_cudnn", "_set_cudnn_allow_tf32",
            "_set_cudnn_benchmark", "_set_cudnn_depthwise_kernel", "_set_cudnn_deterministic",
            "_set_cudnn_enabled", "_set_sdp_use_cudnn"
        ],
        "graph_frontend_binding": False,
    },
    "internal_engine_string_note": (
        "Raw strings (-a) in two internal engine libraries contain CUTLASS-epilogue tag names: "
        "libcudnn_engines_precompiled.so.9 (3 matches: kHardSwish, hard_swish, ScaledHardSwish) and "
        "libcudnn_engines_tensor_ir.so.9 (2 matches: kHardSwish, hard_swish). These are internal "
        "engine/kernel tag strings, not public API: no exported symbol (nm -D) and no public header "
        "enum/attribute exposes hardswish, and no CUDNN_POINTWISE_/CUDNN_ACTIVATION_ mode can request it."
    ),
    "dispatch": "aten::hardswish CUDA kernel registered at RegisterCUDA_0.cpp:40914; no cuDNN/CUDNN dispatch key or kernel; torch.profiler shows only the ATen vectorized_elementwise_kernel hardswish kernel.",
}

# --- assemble ---
out = {
    "schema": "hgkda.hardswish_provenance.native_entries_probe/v1",
    "operator": "hardswish",
    "task": str(T),
    "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "environment": {
        **native["info"],
        "triton": "3.8.0",
        "nvidia_cudnn_cu13_dist": "9.24.0.43",
        "device_python": "/home/songpl/profiling-survey-experiments/NVIDIA-SOFTMAX-NSYS-NCU-20261106/.venv/bin/python",
        "ncu": "/usr/local/NVIDIA-Nsight-Compute-2026.3/ncu",
    },
    "baseline_pool": {
        "reference_kind": "rtx5090_best_of_native_hardswish_entries_and_flag_gems_hardswish",
        "baseline": "min(native torch 2.14.1+cu130 F.hardswish(x), torch._C._nn.hardswish(x), torch.ops.aten.hardswish(x) ATen CUDA hardswish_kernel_cuda full-calls, FlagGems 28edd388 hardswish full-call) on RTX 5090 (cuDNN 9.24 has no hardswish primitive or PyTorch binding)",
        "pool_entries": [
            "native_functional = F.hardswish(x)",
            "native_c_nn = torch._C._nn.hardswish(x)",
            "native_aten = torch.ops.aten.hardswish(x)",
            "flag_gems = FlagGems 28edd388 hardswish full-call (self-contained transcription; not probed here)",
        ],
        "control_only_entries": [
            "native_nn_module = torch.nn.Hardswish()(x)",
            "native_aten_out = torch.ops.aten.hardswish.out(x, out=empty_like(x))",
        ],
        "vendor_counterpart": "ATen CUDA hardswish_kernel_cuda (vectorized_elementwise_kernel<4, hardswish_kernel...>); cuDNN 9.24 has no hardswish primitive or PyTorch binding",
        "fairness": {
            "contract": "out-of-place; returns a freshly allocated dense tensor; x not mutated; output does not alias x",
            "timing_cases": 12,
            "timing_cases_contiguous": True,
            "tolerances": {"float16": {"atol": 0.015, "rtol": 0.015}, "bfloat16": {"atol": 0.015, "rtol": 0.015}, "float32": {"atol": 0.0001, "rtol": 0.0001}},
            "equal_nan": True,
            "required_matched_ratio": 1.0,
            "dtypes": ["float16", "bfloat16", "float32"],
            "timing_shapes": [[1024], [65536], [1048576], [4096, 4096]],
        },
    },
    "method": native["method"],
    "dispatch": {
        "summary": "All native out-of-place entries dispatch to the same ATen CUDA kernel (vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::hardswish_kernel...>); no cuDNN kernel is ever launched. Observed kernel name includes the torch 2.14.1 lambda chain {lambda()#1}::{lambda()#3}::{lambda(c10::Half)#1} (or ::{lambda(float)#1} for fp32); the expected '...::{lambda(c10::Half)#1}' shape matches this observed name.",
        "kernel_names_by_case": native["dispatch_kernel_names"],
        "bit_identity": native["bit_identity"],
    },
    "native_entry_timings": native["timings"],
    "torch_compile_probe": compile_probe,
    "ncu": ncu,
    "cudnn": cudnn,
    "flag_gems": {
        "repo": "/home/songpl/orca/projects/kda/Ascend-Optimization/development/dependencies/third_party/FlagGems",
        "commit": "28edd388faff9e982e7fbb3a196e54a2eda30e59",
        "commit_date": "2026-12-25 15:15:23 +0800",
        "commit_subject": "support profiling with other kernel",
        "worktree_clean": True,
        "upstream_import": "fails: ModuleNotFoundError: No module named 'sqlalchemy' (see provenance/upstream_import_failure.txt); sqlalchemy intentionally not installed",
        "copied_files_sha256": {
            "provenance/flag_gems_ops_hardswish.py": "180657de6cf100f6a1b6ada4570ef2c584512c0afbaf350d1fd6a608d390d636",
            "provenance/flag_gems_ops_hardswish_.py": "d60c59a48644d3383d7e0b33c394b51226bb3802c62609f2df750137ceb3ca44",
            "provenance/flag_gems_test_hardswish.py": "e7aa7ea622ff8a21bc220881666dc38c5012039164b7d14ced037f42bfa0808e",
        },
        "note": "FlagGems baseline is outside this probe's timing scope (this JSON covers native entries and compile/ncu/cuDNN provenance); its timings come from the trusted evaluator.",
    },
    "notes": [
        "All timings are informational probe measurements, not formal scores; final baseline minima come from the trusted evaluator (eval.py interleaved_timing).",
        "Primary timing metric mirrors eval.py: batched CUDA-event elapsed / iters over 9 rounds, median across rounds, entry order rotated per round; iters = 1000/500/100/30 for <=1024/<=65536/<=1048576/>1048576 elements. Secondary host_loop_us (perf_counter around the iters loop) is informational.",
        "Small-shape native differences (<1 us) are near host/measurement noise: native_c_nn is usually fastest at 1024-1M elements, native_aten ~0.7-0.9 us slower, controls slightly slower than the pool; at 4096x4096 fp32 all three pool entries are within ~0.3 us (median winner varies).",
        "At 4096x4096 fp32 the event-timed calls are ~74 us; at 4096x4096 fp16/bf16 ~12.6 us; at 1024-1M elements ~8.0-9.2 us (host dispatch bound).",
        "torch.compile is informational and NOT in the baseline pool: it is a shape-specialized Inductor graph-compiled path (Triton kernel triton_poi_fused_hardswish_0), not a vendor cuDNN/CUDA primitive; it adds ~18-21 us of Python guard/dispatch overhead over the native full call on small/medium/large-fp16 shapes (2.6x-3.5x slower) and was only ~2.3-3.0% faster on 4096x4096 fp32 in 3 probes, which is within noise and does not justify a non-primitive baseline.",
        "No files outside provenance/ were modified; no packages installed; no commits; no full evaluations run; run directories untouched.",
    ],
    "artifacts": {},
}

# artifact hashes (provenance-relative) for data/evidence files
for rel in [
    "flag_gems_ops_hardswish.py", "flag_gems_ops_hardswish_.py", "flag_gems_test_hardswish.py",
    "flag_gems_commit.txt", "upstream_import_failure.txt",
    "ncu-probe/facts.json", "ncu-probe/ncu.csv", "ncu-probe/ncu.log",
    "probes/probe_native.py", "probes/probe_compile.py", "probes/ncu_driver.py",
    "probes/build_probe_json.py",
    "probes/probe_native.log", "probes/compile_probe_run1.log",
    "probes/compile_probe_run2.log", "probes/compile_probe_run3.log",
    "probes/torch_compile_probe_run1.json", "probes/torch_compile_probe_run2.json",
    "probes/torch_compile_probe_run3.json", "probes/ncu_triage_stdout.txt",
    "probes/ncu_stale_attempt.log", "probes/ncu_versions.txt",
    "probes/aten_dispatch_dump.txt", "probes/torch_c_cudnn_bindings.txt",
    "probes/cudnn_evidence.txt", "probes/flag_gems_import_stdout.txt",
    "probes/flag_gems_import_stderr.txt",
]:
    p = P / rel
    if p.exists():
        out["artifacts"][f"provenance/{rel}"] = hashlib.sha256(p.read_bytes()).hexdigest()

dest = P / "native_entries_probe.json"
dest.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
print("wrote", dest, dest.stat().st_size, "bytes")
