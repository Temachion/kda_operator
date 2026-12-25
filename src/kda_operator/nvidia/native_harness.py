"""Pinned native NVIDIA full-call contract harness (see README.md).

Correctness, supplementary checks and full-call timing execute on the local CUDA
device; bundles, identities and request settings come from an explicit operator
directory plus the HG-KDA request. Nothing here relaxes the frozen contract.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import traceback
import uuid
from pathlib import Path

API_VERSION = 'v6.2'
HARNESS_VERSION = 'nvidia-native-harness/1'
REPORTED_DEVICE = 'cuda:0'


def sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def read_jsonl(path):
    with Path(path).open(encoding='utf8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')


def imported(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def device_of(reference):
    """The reference declares its own target; map that target onto this backend."""
    target = getattr(reference, 'REFERENCE_DEVICE', 'target')
    if target in ('target', 'cuda', 'cuda:0'):
        return REPORTED_DEVICE
    raise SystemExit(f'reference target {target!r} is not the CUDA backend')


def contract_identity(operator):
    operator = Path(operator)
    return {
        'operator': operator.name,
        'contract': {name: sha256_file(operator / 'contracts' / name)
                     for name in ('definition.json', 'oracle.py', 'correctness.jsonl', 'timing.jsonl')},
        'reference': {name: sha256_file(operator / 'references/pytorch' / name)
                      for name in ('definition.json', 'oracle.py', 'correctness.jsonl', 'timing.jsonl')},
        'checks': {str(path.relative_to(operator)): sha256_file(path)
                   for path in sorted((operator / 'checks').glob('*.py'))},
        'harness': {'version': HARNESS_VERSION, 'path': str(Path(__file__).resolve()),
                    'sha256': sha256_file(__file__)},
    }


# ---------------------------------------------------------------- correctness


def storage_guards(inputs):
    """Sentinel every element of a small non-contiguous view's storage that the
    view does not address, so an out-of-view write is detected."""
    import torch
    guards = []
    for name, tensor in inputs.items():
        if not isinstance(tensor, torch.Tensor) or tensor.is_contiguous() or tensor.numel() > 65536:
            continue
        size = tensor.untyped_storage().nbytes() // tensor.element_size()
        if size > 262144 or any(s < 0 for s in tensor.stride()):
            continue
        indices = torch.full(tuple(tensor.shape), tensor.storage_offset(), dtype=torch.int64)
        for dim, (n, stride) in enumerate(zip(tensor.shape, tensor.stride())):
            shape = [1] * tensor.ndim
            shape[dim] = n
            indices += torch.arange(n).reshape(shape) * stride
        occupied = torch.zeros(size, dtype=torch.bool)
        occupied[indices.flatten()] = True
        gap = (~occupied).to(tensor.device)
        if not gap.any().item():
            continue
        storage = torch.as_strided(tensor, (size,), (1,), storage_offset=0)
        storage[gap] = 37
        guards.append((name, storage, gap, storage[gap].clone()))
    return guards


def assert_same(actual, expected, tolerance):
    import torch
    torch.testing.assert_close(actual, expected, atol=tolerance['atol'], rtol=tolerance['rtol'],
                               equal_nan=True)


def check_alias(outs, inputs, definition):
    alias = definition.get('effects', {}).get('returns_alias_of', {})
    for output, param in alias.items():
        index = definition['outputs'].index(output)
        assert outs[index] is inputs[param], f'output {output} is not the aliased input {param}'


def run_correctness(candidate, reference, cases, definition, device):
    import torch
    rows = []
    for case in cases:
        row = dict(case=case['name'], passed=False, check='frozen_correctness')
        try:
            ref_inputs = reference.gen_inputs(case, device)
            inputs = reference.gen_inputs(case, device)
            guards = storage_guards(inputs)
            expected = reference.run(**ref_inputs)
            actual = candidate.run(**inputs)
            torch.cuda.synchronize(device)
            for name, storage, gap, before in guards:
                assert torch.equal(storage[gap], before), f'non-contiguous view wrote adjacent storage: {name}'
            row['storage_guards'] = len(guards)
            refs = list(expected) if isinstance(expected, (list, tuple)) else [expected]
            outs = list(actual) if isinstance(actual, (list, tuple)) else [actual]
            assert len(refs) == len(outs), 'number of outputs differs from the reference'
            for ref, out in zip(refs, outs):
                assert ref.shape == out.shape and ref.dtype == out.dtype, 'output shape/dtype differs'
                assert_same(out, ref, case['tolerance'])
            if case.get('inputs', {}).get('spec', {}).get('shape') not in ([], [0]):
                for out, param in definition.get('effects', {}).get('returns_alias_of', {}).items():
                    index = definition['outputs'].index(out)
                    assert outs[index] is inputs[param], f'output {out} is not the aliased input {param}'
            row['passed'] = True
        except Exception as error:  # keep the reason, continue the contract
            row['error'] = type(error).__name__ + ': ' + str(error)[:2000]
        rows.append(row)
    return rows


def run_value_battery(candidate, reference, device):
    """Multinomial-like magnitudes across all three dtypes, contiguous and strided."""
    import torch
    rows = []
    scales = [1e-1, 1.0, 1e1, 1e2, 1e3, 1e8, 1e20, 1e30]
    cases = read_jsonl(Path(reference.__file__).parent / 'correctness.jsonl')
    for dtype in ('float16', 'bfloat16', 'float32'):
        dt = getattr(torch, dtype)
        tol = next(c['tolerance'] for c in cases if c['inputs']['spec']['dtype'] == dtype)
        generator = torch.Generator().manual_seed(4242)
        values = torch.rand((8 * len(scales) * 2,), generator=generator, dtype=torch.float32)
        values = values[values > 0].repeat(4)[:8 * len(scales) * 2]
        values = torch.cat([values * s for s in scales])[:8 * len(scales) * 2].to(dt)
        for strided in (False, True):
            row = dict(case=f'value-battery-{dtype}-{"strided" if strided else "contiguous"}',
                       passed=False, check='magnitude_battery')
            try:
                if strided:
                    backing = torch.empty((values.numel() * 2,), dtype=dt, device=device)
                    tensor = backing[::2]
                    tensor.copy_(values.to(device))
                else:
                    tensor = values.clone().to(device)
                expected = reference.run(A=values.clone().to(device))
                actual = candidate.run(A=tensor)
                torch.cuda.synchronize(device)
                assert actual is tensor, 'did not return the in-place input'
                assert_same(actual, expected, tol)
                row['passed'] = True
            except Exception as error:
                row['error'] = type(error).__name__ + ': ' + str(error)[:2000]
            rows.append(row)
    return rows


def run_edge_battery(candidate, reference, device):
    """Delivered checks/check_edges.py cases: special values, math boundaries,
    tail blocks, strided views with storage sentinels (device swapped to CUDA)."""
    import torch
    contract = read_jsonl(Path(reference.__file__).parent / 'correctness.jsonl')
    rows = []
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        info = torch.finfo(dtype)
        values = torch.tensor([0., -0., float('nan'), float('inf'), -float('inf'), -1., 1.,
                               info.tiny, info.tiny * info.eps, info.max, info.eps, 1 - info.eps,
                               1 + info.eps, -info.tiny], dtype=dtype)
        boundaries = torch.tensor([2 / 3, 4 / 3, 1., 2., info.tiny], dtype=dtype)
        values = torch.cat([values, boundaries,
                            torch.nextafter(boundaries, torch.full_like(boundaries, float('inf'))),
                            torch.nextafter(boundaries, torch.full_like(boundaries, -float('inf')))])
        tol = next(c['tolerance'] for c in contract if c['inputs']['spec']['dtype'] == str(dtype).split('.')[-1])
        for strided in (False, True):
            row = dict(case='edges-' + str(dtype).split('.')[-1] + ('-strided' if strided else ''),
                       dtype=str(dtype), strided=strided, elements=values.numel(), passed=False,
                       check='special_values_and_math_boundaries')
            try:
                sentinel = torch.full((2 * values.numel() + 3,), 37., dtype=dtype, device=device)
                tensor = sentinel[1:1 + 2 * values.numel():2] if strided else values.to(device)
                if strided:
                    tensor.copy_(values)
                    untouched = torch.ones_like(sentinel, dtype=torch.bool)
                    untouched[1:1 + 2 * values.numel():2] = False
                    before = sentinel[untouched].clone()
                expected = reference.run(A=values.to(device))
                actual = candidate.run(A=tensor)
                torch.cuda.synchronize(device)
                assert actual is tensor, 'did not return the in-place input'
                if strided:
                    assert torch.equal(sentinel[untouched], before), 'wrote outside the strided view'
                assert_same(actual, expected, tol)
                row['passed'] = True
            except Exception as error:
                row['error'] = type(error).__name__ + ': ' + str(error)[:2000]
            rows.append(row)
    return rows


def run_supplement(cases, tolerance, device, reference):
    """Independent layout semantics and a same-shape pointer-alignment sequence
    (offsets 0,1,3,0). Same checks as the delivered supplementary layer."""
    import torch
    rows = []
    oracle = reference
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        def makers(original):
            return {
                'empty': lambda: torch.empty(0, dtype=dtype, device=device),
                'scalar': lambda: original[0, 0].clone(),
                'offset': lambda: original.flatten()[1:67],
                'transpose': lambda: original.t(),
                'slice2d': lambda: original[1:8:2, 2:12:3],
                'permuted3d': lambda: original.flatten()[:72].reshape(3, 4, 6).permute(2, 0, 1),
                'tail': lambda: original.flatten()[:113],
            }
        for kind in ('empty', 'scalar', 'offset', 'transpose', 'slice2d', 'permuted3d', 'tail'):
            row = dict(case='additional-' + str(dtype) + '-' + kind, passed=False,
                       check='independent_layout_semantics')
            made = None
            try:
                def build():
                    nonlocal made
                    original = torch.randn((9, 13), generator=torch.Generator().manual_seed(91731)).to(
                        dtype=dtype, device=device)
                    return makers(original)[kind]()
                actual_input = build()
                made = actual_input
                reference_tensor = actual_input.clone()
                expected = oracle.run(A=reference_tensor)
                guards = storage_guards(dict(A=actual_input))
                actual = SUPPLEMENT_CANDIDATE.run(A=actual_input)
                torch.cuda.synchronize(device)
                assert torch._C._is_alias_of(actual, actual_input) if actual_input.numel() else actual.numel() == 0, \
                    'not the in-place alias'
                assert_same(actual, expected, tolerance[dtype])
                for _, storage, gap, before in guards:
                    assert torch.equal(storage[gap], before), 'wrote outside the view'
                row['passed'] = True
            except Exception as error:
                row['error'] = type(error).__name__ + ': ' + str(error)[:2000]
            _ = made
            rows.append(row)
        row = dict(case='additional-' + str(dtype) + '-alignment-sequence', passed=False,
                   check='same_shape_pointer_alignment')
        try:
            cpu = torch.randn((1024,), generator=torch.Generator().manual_seed(110730)).to(dtype)
            base = torch.full((1032,), 37., dtype=dtype, device=device)
            offsets = [0, 1, 3, 0]
            for offset in offsets:
                base.fill_(37.)
                tensor = base[offset:offset + 1024]
                tensor.copy_(cpu)
                expected = oracle.run(A=tensor.clone())
                actual = SUPPLEMENT_CANDIDATE.run(A=tensor)
                torch.cuda.synchronize(device)
                assert_same(actual, expected, tolerance[dtype])
                assert torch._C._is_alias_of(actual, tensor), 'not the in-place alias'
                assert torch.all(base[:offset] == 37).item() and torch.all(base[offset + 1024:] == 37).item(), \
                    'offset view wrote adjacent storage'
            row.update(passed=True, offset_sequence=offsets, elements=1024)
        except Exception as error:
            row['error'] = type(error).__name__ + ': ' + str(error)[:2000]
        rows.append(row)
    return rows


SUPPLEMENT_CANDIDATE = None


def run_fresh_inputs_streams(candidate, reference, cases, timing_cases, operator, device):
    """Same shapes, new data and a new stream: cached code must not replay values
    or launch on a stale stream."""
    import copy
    import torch
    representative = {}
    for case in cases:
        spec = case.get('inputs', {}).get('spec', {})
        representative.setdefault((spec.get('dtype'), bool(spec.get('strided'))), case)
    for case in reversed(timing_cases):
        spec = case.get('inputs', {}).get('spec', {})
        representative.setdefault((spec.get('dtype'), 'large'), case)
    streams = [torch.cuda.current_stream(device), torch.cuda.Stream(device=device)]
    rows = []
    for case in representative.values():
        for index, stream in enumerate(streams):
            row = dict(case=case['name'] + '-fresh-stream-' + str(index), passed=False,
                       check='fresh_input_and_stream')
            try:
                fresh = copy.deepcopy(case)
                fresh['seed'] = fresh.get('seed', 0) + 100003 + index
                with torch.cuda.stream(stream):
                    ref_inputs = reference.gen_inputs(fresh, device)
                    inputs = reference.gen_inputs(fresh, device)
                    expected = reference.run(**ref_inputs)
                    actual = candidate.run(**inputs)
                    refs = list(expected) if isinstance(expected, (list, tuple)) else [expected]
                    outs = list(actual) if isinstance(actual, (list, tuple)) else [actual]
                    assert len(refs) == len(outs)
                    snapshots = [out.clone() for out in outs]
                    expected_snapshots = [ref.clone() for ref in refs]
                stream.synchronize()
                for ref, out in zip(expected_snapshots, snapshots):
                    assert_same(out, ref, fresh['tolerance'])
                row['passed'] = True
            except Exception as error:
                row['error'] = type(error).__name__ + ': ' + str(error)[:2000]
            rows.append(row)
    del operator
    return rows


def run_views(candidate, reference, device):
    """Alias and layout semantics beyond the random contract: transposed,
    sliced, offset views, views switching streams, and empty tensors."""
    import torch
    cases = read_jsonl(Path(reference.__file__).parent / 'correctness.jsonl')
    tol = next(c['tolerance'] for c in cases if c['inputs']['spec']['dtype'] == 'float32')
    generators = {
        '2d-transpose-view': lambda: (lambda b: b.transpose(0, 1))(torch.rand((37, 23), device=device) * 3 + .1),
        '2d-column-slice': lambda: (lambda b: b[:, 1::3])(torch.rand((17, 32), device=device) * 3 + .1),
        '3d-storage-offset-view': lambda: (lambda b: b[2:9, :, ::2])(torch.rand((11, 5, 14), device=device) * 3 + .1),
        '4d-non-contiguous': lambda: (lambda b: b.permute(1, 3, 0, 2))(torch.rand((5, 7, 3, 9), device=device) * 3 + .1),
        'empty': lambda: torch.empty((0,), device=device),
        'single': lambda: (torch.rand((1,), device=device) + .1),
    }
    rows = []
    for name, builder in generators.items():
        row = dict(case='view-' + name, passed=False, check='layout_and_alias')
        try:
            tensor = builder()
            expected = reference.run(A=tensor.clone())
            layout = (tuple(tensor.shape), tuple(tensor.stride()), tensor.storage_offset())
            actual = candidate.run(A=tensor)
            torch.cuda.synchronize(device)
            assert layout == (tuple(actual.shape), tuple(actual.stride()), actual.storage_offset()), \
                'view metadata changed'
            assert actual.data_ptr() == tensor.data_ptr(), 'returned a different tensor'
            assert_same(actual, expected, tol)
            row['passed'] = True
        except Exception as error:
            row['error'] = type(error).__name__ + ': ' + str(error)[:2000]
        rows.append(row)
    return rows


def verify(operator, source, output):
    import torch
    operator = Path(operator)
    output = Path(output)
    if output.exists():
        raise SystemExit('output exists: ' + str(output))
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    reference = imported('native_oracle', operator / 'references/pytorch/oracle.py')
    device = device_of(reference)
    definition = read_json(operator / 'references/pytorch/definition.json')
    cases = read_jsonl(operator / 'references/pytorch/correctness.jsonl')
    timing_cases = read_jsonl(operator / 'references/pytorch/timing.jsonl')
    candidate = imported('native_candidate', source)
    global SUPPLEMENT_CANDIDATE
    SUPPLEMENT_CANDIDATE = candidate
    tolerance = {getattr(torch, name): next(c['tolerance'] for c in cases
                                            if c['inputs']['spec']['dtype'] == name)
                 for name in ('float16', 'bfloat16', 'float32')}
    digest = sha256_file(source)
    rows = []
    groups = []
    for name, function in (('frozen_correctness', lambda: run_correctness(candidate, reference, cases, definition, device)),
                           ('fresh_input_and_stream', lambda: run_fresh_inputs_streams(candidate, reference, cases, timing_cases, operator, device)),
                           ('magnitude_battery', lambda: run_value_battery(candidate, reference, device)),
                           ('special_values_and_math_boundaries', lambda: run_edge_battery(candidate, reference, device)),
                           ('layout_and_alias', lambda: run_views(candidate, reference, device)),
                           ('supplementary_layout_and_alignment',
                            lambda: run_supplement(cases, tolerance, device, reference))):
        produced = function()
        rows.extend(produced)
        groups.append(dict(group=name, passed=sum(1 for r in produced if r['passed']), total=len(produced)))
    passed = sum(1 for r in rows if r['passed'])
    result = dict(schema='hgkda.native-verify/v1', operator=operator.name, device=torch.cuda.get_device_name(0),
                  device_index=0, torch=torch.__version__, cuda=torch.version.cuda,
                  source_sha256=digest, total=len(rows), passed=passed, groups=groups,
                  cases=rows, identity=contract_identity(operator),
                  reference='CUDA/PyTorch oracle.run of references/pytorch',
                  recorded_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    write_json(output, result)
    return result


# ---------------------------------------------------------------- timing


def time_call(function, argument, settings, device):
    """Median CUDA-event span of the complete call, warmed for warmup_ms and
    repeated to fill benchmark_ms, over num_trials independent trials."""
    import torch
    stream = torch.cuda.current_stream(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    warmup_s = settings['warmup_ms'] / 1000.0
    stream.synchronize()
    window_s = settings['benchmark_ms'] / 1000.0
    trial_means = []
    for _ in range(int(settings['num_trials'])):
        stream.synchronize()
        deadline = time.perf_counter() + warmup_s
        while time.perf_counter() < deadline:
            function(argument)
        torch.cuda.synchronize(device)
        calls = 0
        wall = time.perf_counter()
        while time.perf_counter() - wall < 0.05:
            function(argument)
            calls += 1
        torch.cuda.synchronize(device)
        per_call = max((time.perf_counter() - wall) / max(calls, 1), 1e-9)
        repeats = max(1, min(int(window_s / per_call), 20000))
        out = None
        start.record(stream)
        for _ in range(repeats):
            out = function(argument)
        end.record(stream)
        end.synchronize()
        trial_means.append(start.elapsed_time(end) / repeats)
        del out
    trial_means.sort()
    return trial_means[len(trial_means) // 2], trial_means


def accuracy_of(candidate, reference, case, device):
    """Re-run the timing case with a fixed seed and report the candidate error."""
    import torch
    fixed = dict(case, seed=case.get('seed', 0))
    ref_inputs = reference.gen_inputs(fixed, device)
    inputs = reference.gen_inputs(fixed, device)
    expected = reference.run(**ref_inputs)
    actual = candidate.run(**inputs)
    torch.cuda.synchronize(device)
    ref = expected.float()
    got = actual.float()
    finite = torch.isfinite(ref) & torch.isfinite(got)
    if not finite.any():
        return 0.0, 0.0, 1.0
    difference = (got[finite] - ref[finite]).abs()
    denominator = ref[finite].abs().clamp_min(1e-30)
    return (float(difference.max()) if difference.numel() else 0.0,
            float((difference / denominator).max()) if difference.numel() else 0.0,
            1.0)


def evaluate(operator, request_path, output):
    import torch
    operator = Path(operator)
    output = Path(output)
    if output.exists():
        raise SystemExit('output exists: ' + str(output))
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    request = read_json(request_path)
    settings = request['settings']
    source = request['implementation']['sources'][0]['content']
    source_path = output.parent / (sha256_bytes(source.encode('utf8'))[:12] + '-submitted.py')
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text(source, encoding='utf8')
    digest = sha256_file(source_path)
    reference = imported('native_oracle', operator / 'references/pytorch/oracle.py')
    device = device_of(reference)
    definition = read_json(operator / 'references/pytorch/definition.json')
    cases = read_jsonl(operator / 'references/pytorch/correctness.jsonl')
    timing_cases = read_jsonl(operator / 'references/pytorch/timing.jsonl')
    candidate = imported('native_candidate', source_path)
    info = torch.cuda.get_device_name(0)
    per_workload = []
    for row in run_correctness(candidate, reference, cases, definition, device):
        row.update(uuid=row['case'], axes={}, phase='correctness', speedup=None, latency_ms=None,
                   reference_latency_ms=None, metrics={}, log=row.get('error', ''))
        per_workload.append(row)
    speedups = []
    for case in timing_cases:
        row = dict(uuid=case['name'], axes=case.get('inputs', {}).get('spec', {}), phase='timing',
                   status='FAILED', speedup=None, latency_ms=None, reference_latency_ms=None,
                   metrics={}, log='')
        try:
            generated = reference.gen_inputs(case, device)
            expected = reference.run(**reference.gen_inputs(case, device))
            actual = candidate.run(**generated)
            torch.cuda.synchronize(device)
            assert_same(actual, expected, case['tolerance'])
            assert actual is generated['A'], 'did not return the in-place input'
            abs_err, rel_err, matched = accuracy_of(candidate, reference, case, device)
            cand_seconds, cand_trials = time_call(candidate.run, generated['A'], settings, device)
            ref_seconds, ref_trials = time_call(lambda tensors: reference.run(**tensors),
                                                generated, settings, device)
            row.update(status='PASSED', speedup=ref_seconds / cand_seconds,
                       latency_ms=cand_seconds * 1000.0, reference_latency_ms=ref_seconds * 1000.0,
                       abs_err=abs_err, rel_err=rel_err, matched_ratio=matched,
                       metrics=dict(candidate_trials_ms=[s * 1000.0 for s in cand_trials],
                                    reference_trials_ms=[s * 1000.0 for s in ref_trials]))
            speedups.append(row['speedup'])
        except Exception as error:
            row['log'] = type(error).__name__ + ': ' + str(error)[:2000]
        per_workload.append(row)
    passed = sum(1 for r in per_workload if r['phase'] == 'timing' and r.get('status') == 'PASSED'
                 or r['phase'] == 'correctness' and r.get('passed'))
    geo = math.exp(sum(math.log(s) for s in speedups) / len(speedups)) if speedups else 0.0
    worst = min((r for r in per_workload if r['phase'] == 'timing'), key=lambda r: r['speedup'] or 0.0)
    timing_rows = [r for r in per_workload if r['phase'] == 'timing']
    result = dict(
        api_version=API_VERSION, request_id=request.get('binding', {}).get('bundle_id'), device=REPORTED_DEVICE,
        server_backend='cuda-native', gpu=info, torch=torch.__version__, cuda=torch.version.cuda,
        reference_source='primary',
        status='PASSED' if passed == len(per_workload) else 'FAILED',
        is_hack=False, hack_reason='',
        geo_mean=geo, min_speedup=worst.get('speedup') or 0.0, worst_workload_uuid=worst['uuid'],
        latency_ms=sum(r['latency_ms'] or 0.0 for r in timing_rows),
        abs_err=max([r.get('abs_err') or 0.0 for r in timing_rows] or [0.0]),
        rel_err=max([r.get('rel_err') or 0.0 for r in timing_rows] or [0.0]),
        num_workloads=len(per_workload), num_passed=passed, timing_skipped=False,
        log='', per_workload=per_workload,
        settings=settings, source_sha256=digest,
        identity=contract_identity(operator), harness_version=HARNESS_VERSION,
        clock=dict(sm_mhz=None, mem_mhz=None),
        recorded_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    write_json(output / 'result.json', result)
    return result


# ---------------------------------------------------------------- service


def serve(port, root):
    """KGS-compatible evaluation route for hgkda.adapters.kgs.evaluate."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    root = Path(root)
    bundles = root / 'bundles'
    operations = root / 'operations'
    bundles.mkdir(parents=True, exist_ok=True)
    operations.mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, format, *args):
            sys.stderr.write('harness-service %s - %s\n' % (self.address_string(), format % args))

        def reply(self, status, value):
            raw = json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == '/status':
                self.reply(200, dict(status='ok', api_version=API_VERSION, backend='cuda-native',
                                     harness=HARNESS_VERSION))
            else:
                self.reply(404, dict(status='error', message='unknown endpoint ' + self.path))

        def do_PUT(self):
            length = int(self.headers.get('Content-Length') or 0)
            raw = self.rfile.read(length)
            if not self.path.startswith('/operator-bundles/'):
                self.reply(404, dict(status='error', message='unknown endpoint ' + self.path))
                return
            digest = sha256_bytes(raw)
            target = bundles / (digest + '.tar')
            if target.exists():
                assert target.read_bytes() == raw
            else:
                target.write_bytes(raw)
            self.reply(200, dict(status='ok', bundle_id='sha256:' + digest, sha256=digest))

        def do_POST(self):
            if self.path != '/evaluate':
                self.reply(404, dict(status='error', message='unknown endpoint ' + self.path))
                return
            operation = self.headers.get('X-KernelGen-Operation-Id')
            if not operation:
                self.reply(400, dict(status='error', message='missing operation id'))
                return
            length = int(self.headers.get('Content-Length') or 0)
            request = json.loads(self.rfile.read(length) or b'{}')
            bundle = operations / operation / 'request.json'
            if bundle.exists():
                if read_json(bundle) != request:
                    self.reply(409, dict(status='error', message='operation already used with another request'))
                    return
            else:
                write_json(bundle, request)
                operator = Path(os.environ.get('HARNESS_OPERATOR_DIR', root / 'operator'))
                result_dir = operations / operation / 'result'
                result_dir.mkdir(parents=True, exist_ok=False)
                try:
                    evaluate(operator, bundle, result_dir)
                except Exception as error:
                    write_json(operations / operation / 'error.json',
                               dict(error=traceback.format_exc()[-8000:]))
                    self.reply(500, dict(status='error', message=str(error)[:2000]))
                    return
            self.reply(200, read_json(bundle.parent / 'result' / 'result.json'))

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.daemon_threads = True
    print(json.dumps(dict(status='serving', url=f'http://127.0.0.1:{port}', root=str(root))), flush=True)
    server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    evaluation = actions.add_parser('evaluate')
    evaluation.add_argument('--operator-dir', type=Path, required=True)
    evaluation.add_argument('--request', type=Path, required=True)
    evaluation.add_argument('--output', type=Path, required=True)
    verification = actions.add_parser('verify')
    verification.add_argument('--operator-dir', type=Path, required=True)
    verification.add_argument('--source', type=Path, required=True)
    verification.add_argument('--output', type=Path, required=True)
    service = actions.add_parser('serve')
    service.add_argument('--port', type=int, required=True)
    service.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'evaluate':
        result = evaluate(args.operator_dir, args.request, args.output)
        print(json.dumps(dict(status=result['status'], geo_mean=result['geo_mean'],
                              min_speedup=result['min_speedup'], passed=result['num_passed'],
                              total=result['num_workloads']), allow_nan=False))
    elif args.action == 'verify':
        result = verify(args.operator_dir, args.source, args.output)
        print(json.dumps(dict(passed=result['passed'], total=result['total'],
                              groups=result['groups']), allow_nan=False))
    else:
        serve(args.port, args.root)


if __name__ == '__main__':
    main()
