"""Compare archived RTX 5090 kernels with a source checkout of FlagGems."""

import argparse
from dataclasses import replace
from importlib import import_module
import json
import math
from pathlib import Path
from statistics import geometric_mean, median
import subprocess
from types import SimpleNamespace

import torch
import triton

from . import native_harness as native

ENTRIES = {
    'apply_rotary_pos_emb': ('fused.rotary_embedding', 'apply_rotary_pos_emb'),
    'cross_entropy_loss': ('fused.cross_entropy_loss', 'cross_entropy_loss'),
    'image_resize_normalize': ('ops.upsample_bilinear2d', 'upsample_bilinear2d'),
    'log10_': ('ops.log10', 'log10_'),
    'rad2deg_': ('ops.rad2deg', 'rad2deg_'),
    'scatter_block_update': ('ops.index_put', 'index_put_'),
    'selu_': ('ops.selu_', 'selu_'),
}
UNARY = {'log10_', 'rad2deg_', 'selu_'}
EXTRA_FILES = ('eval.py', 'reference.py', 'cases.json', 'supplementary_cases.json')


def adapt(operator, entry):
    if operator in UNARY:
        def unary(A):
            return entry(A)
        return unary
    if operator == 'apply_rotary_pos_emb':
        def rope(q, k, cos, sin, layout=0, rotaryMode='half'):
            if layout == 1:
                q, k = q.transpose(1, 2), k.transpose(1, 2)
            positions = None
            if cos.ndim == 3:
                b, s = q.shape[:2]
                positions = torch.arange(b * s, device=q.device).view(b, s)
                cache_shape = (b, s, cos.shape[-1])
                cos = cos.expand(cache_shape).reshape(b * s, -1)
                sin = sin.expand(cache_shape).reshape(b * s, -1)
            outputs = entry(q.contiguous(), k.contiguous(), cos.contiguous(), sin.contiguous(),
                            position_ids=positions, rotary_interleaved=rotaryMode == 'interleaved')
            return tuple(out.transpose(1, 2).contiguous() for out in outputs) if layout == 1 else outputs
        return rope
    if operator == 'image_resize_normalize':
        def resize(x, mean, std, out_h=224, out_w=224, align_corners=False):
            resized = entry(x.to(torch.float32).contiguous(), (out_h, out_w), align_corners)
            return ((resized - mean.float().view(1, -1, 1, 1)) /
                    std.float().view(1, -1, 1, 1)).to(x.dtype)
        return resize
    if operator == 'scatter_block_update':
        def scatter(inp, idx, upd):
            return entry(inp, (idx[:, 0], idx[:, 1]), upd, accumulate=False)
        return scatter
    return entry


def frozen_files(directory):
    meta = native.read_json(directory / 'score.json')
    names = ['optimized.py']
    if meta['replay'] == 'native':
        names.extend('references/pytorch/' + name for name in
                     ('definition.json', 'oracle.py', 'correctness.jsonl', 'timing.jsonl'))
    else:
        names.extend(name for name in EXTRA_FILES if name in meta['files'])
    files = {name: native.sha256_file(directory / name) for name in names}
    if any(digest != meta['files'][name] for name, digest in files.items()):
        raise RuntimeError(f'{directory.name}: frozen artifacts do not match score.json')
    return meta, files


def check_pair(function, baseline, candidate):
    result = {}
    for label, impl in [('flaggems', baseline), ('candidate', candidate)]:
        try:
            result[label] = function(impl)
        except (AssertionError, RuntimeError, ValueError, TypeError) as error:
            result[label] = {'passed': False, 'error': str(error)[:1000]}
    return result


def timing_row(case_id, pair, measure):
    row = {'case_id': case_id, 'correctness': pair}
    if all(check['passed'] for check in pair.values()):
        try:
            base_ms, cand_ms, samples = measure()
            if not all(math.isfinite(ms) and ms > 0 for ms in (base_ms, cand_ms)):
                raise RuntimeError('invalid CUDA event latency')
            row.update(flaggems_ms=base_ms, candidate_ms=cand_ms, speedup=base_ms / cand_ms,
                       samples_ms=samples)
        except (AssertionError, RuntimeError, ValueError, TypeError) as error:
            row['timing_error'] = str(error)[:1000]
    return row


def time_unary(baseline, candidate, source):
    target = torch.empty_like(source)
    calls = (baseline, candidate)
    for fn in calls:
        for _ in range(5):
            target.copy_(source)
            fn(target)
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(40)]
    for trial in range(20):
        for index in (trial % 2, 1 - trial % 2):
            start, end = events[2 * trial + index]
            target.copy_(source)
            start.record()
            calls[index](target)
            end.record()
    torch.cuda.current_stream().synchronize()
    samples = [[start.elapsed_time(end) for start, end in events[index::2]] for index in range(2)]
    return median(samples[0]), median(samples[1]), dict(zip(('flaggems', 'candidate'), samples))


def run_unary(directory, baseline, candidate):
    ref_dir = directory / 'references/pytorch'
    reference = native.imported('flaggems_oracle', ref_dir / 'oracle.py')
    definition = native.read_json(ref_dir / 'definition.json')
    device = native.device_of(reference)

    def paired(case):
        return check_pair(lambda fn: native.run_correctness(SimpleNamespace(run=fn), reference,
                                                           [case], definition, device)[0],
                          baseline, candidate)

    cases = native.read_jsonl(ref_dir / 'correctness.jsonl')
    checks = [{'suite': 'official', 'case_id': case['name'], **paired(case)} for case in cases]
    timing = []
    for case in native.read_jsonl(ref_dir / 'timing.jsonl'):
        row = timing_row(case['name'], paired(case),
                         lambda: time_unary(baseline, candidate, reference.gen_inputs(case, device)['A']))
        timing.append(row)
    return checks, timing, {}


def time_task(operator, frozen, case, reference, baseline, candidate):
    if operator == 'scatter_block_update':
        data, indices, update = frozen.build_device_inputs(case, 'official')
        expected = frozen.golden_scatter(data, indices, update)
        first, second = data.clone(), data
        index_copy, update_copy = indices.clone(), update.clone()
        calls = (lambda: baseline(first, indices, update), lambda: candidate(second, indices, update))
        for _ in range(frozen.TIMING_WARMUP):
            for call in calls:
                call()
        torch.cuda.synchronize()
        iters = frozen.timing_iters_for_case(case)
        samples = [[], []]
        for trial in range(frozen.TIMING_TRIALS):
            for index in (trial % 2, 1 - trial % 2):
                samples[index].append(frozen._bench_ms(calls[index], iters))
        if not all(frozen.bitwise_equal(a, b) for a, b in
                   [(first, expected), (second, expected), (indices, index_copy), (update, update_copy)]):
            raise RuntimeError('scatter timing failed the frozen bitwise or mutation checks')
        return median(samples[0]), median(samples[1]), dict(zip(('flaggems', 'candidate'), samples))

    rope = operator == 'apply_rotary_pos_emb'
    resize = operator == 'image_resize_normalize'
    if rope:
        prep = frozen.prepare_case(case, 'official', reference)
        inputs, backings, attrs = prep['dev_inputs'], prep['dev_backings'], prep['attrs']
    elif resize:
        _, inputs, backings, attrs, _ = frozen.build_case_tensors(case, 'official')
    else:
        cpu, attrs, _ = frozen.generate_case_inputs(case, 'official')
        inputs = [x.to(frozen.DEVICE) for x in cpu]
        backings = []
    originals = [x.clone() for x in inputs]
    original_backings = [x.clone() for x in backings]

    def base_call():
        return frozen.call_candidate(baseline, inputs, attrs)

    def cand_call():
        return frozen.call_candidate(candidate, inputs, attrs)

    if rope:
        plan = frozen._plan_timing(frozen._pilot_ms(base_call), frozen._pilot_ms(cand_call))
        result = frozen._bench_interleaved(base_call, cand_call, plan)
        mutated = frozen._timing_mutation_errors(inputs, originals, backings, original_backings)
    else:
        iters = (frozen.timing_iters_for_case(case) if resize else
                 frozen.timing_iters_for_numel(frozen.case_geometry(case)['numel']))
        result = frozen.bench_interleaved(base_call, cand_call, iters)
        mutated = (frozen._check_mutation(inputs, originals, backings, original_backings) if resize else
                   not all(frozen.inputs_unchanged(a, b) for a, b in zip(inputs, originals)))
    if mutated:
        raise RuntimeError('timing mutated frozen inputs')
    base_ms, cand_ms, raw = result
    return base_ms, cand_ms, {'flaggems': raw['golden_ms' if rope else 'baseline_ms'],
                             'candidate': raw['cand_ms']}


def run_task(directory, baseline, candidate, frozen):
    operator = directory.name
    rope = operator == 'apply_rotary_pos_emb'
    scatter = operator == 'scatter_block_update'
    reference = None if scatter else frozen.load_reference()
    cases = frozen.load_cases()

    def check(fn, case, suite):
        if rope:
            row, _ = frozen._runtime_check_candidate(case, reference, suite, fn)
        elif scatter:
            row = frozen.check_case(case, suite, fn)
        else:
            row = frozen.check_case(case, reference, suite, fn)
        return {'passed': bool(row['outputs_pass']),
                **({'error': row.get('error') or row.get('structure_error') or 'incorrect output'}
                   if not row['outputs_pass'] else {})}

    checks, timing = [], []
    for suite, specs in [('official', cases['cases']), ('supplementary', cases['supplementary'])]:
        for case in specs:
            cid = case['case_id']
            pair = check_pair(lambda fn: check(fn, case, suite), baseline, candidate)
            checks.append({'suite': suite, 'case_id': cid, **pair})
            if suite == 'official':
                timing.append(timing_row(cid, pair, lambda: time_task(
                    operator, frozen, case, reference, baseline, candidate)))
    contract = {label: frozen.run_contract_checks(reference, impl) for label, impl in
                [('flaggems', baseline), ('candidate', candidate)]} if rope else {}
    return checks, timing, contract


def git(checkout, *args):
    return subprocess.check_output(['git', '-C', str(checkout), *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flaggems', type=Path, required=True, help='checkout used on PYTHONPATH')
    parser.add_argument('--output', type=Path, required=True, help='new directory for JSON reports')
    parser.add_argument('operators', nargs='*', metavar='OPERATOR')
    args = parser.parse_args()
    if unknown := set(args.operators) - ENTRIES.keys():
        parser.error(f'unknown operators: {", ".join(sorted(unknown))}')
    import flag_gems

    checkout = args.flaggems.resolve()
    package = checkout / 'src/flag_gems'
    if Path(flag_gems.__file__).resolve() != package / '__init__.py':
        parser.error('PYTHONPATH must import FlagGems from --flaggems/src')
    if git(checkout, 'status', '--porcelain', '--', '.'):
        parser.error('FlagGems source must be a clean checkout')
    revision = git(checkout, 'rev-parse', 'HEAD')
    tree = git(checkout, 'rev-parse', 'HEAD:./')
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    for operator in args.operators or ENTRIES:
        directory = Path(__file__).with_name(operator)
        meta, files = frozen_files(directory)
        module_name, symbol = ENTRIES[operator]
        module = import_module('flag_gems.' + module_name)
        entry = getattr(module, symbol)
        codegen = None
        if operator in {'log10_', 'rad2deg_'} and tuple(map(int, triton.__version__.split('.')[:2])) >= (3, 8):
            pointwise = getattr(module, operator.removesuffix('_') + '_func')
            # Triton 3.8 block pointers no longer expose .type.element_ty.
            # Use FlagGems' existing plain-pointer generator, not a replacement kernel.
            pointwise.config = replace(pointwise.config, prefer_block_pointer=False)
            codegen = 'FlagGems plain-pointer codegen (Triton 3.8 compatibility)'
        entry_source = Path(module.__file__).resolve()
        baseline = adapt(operator, entry)
        print(f'{operator}: starting frozen checks', flush=True)
        source = directory / 'optimized.py'
        with torch.no_grad():
            if operator in UNARY:
                candidate = native.imported('flaggems_candidate', source).run
                checks, timing, contract = run_unary(directory, baseline, candidate)
            else:
                frozen = import_module(f'{__package__}.{operator}.eval')
                candidate = frozen.load_candidate(source)
                checks, timing, contract = run_task(directory, baseline, candidate, frozen)
        if len(timing) != meta['timed_cases']:
            raise RuntimeError(f'{operator}: timing workload count differs from the archive')
        ratios = [row['speedup'] for row in timing if 'speedup' in row]
        full = (len(ratios) == len(timing)
                and all(row[key]['passed'] for row in checks for key in ('flaggems', 'candidate'))
                and all(row['passed'] for rows in contract.values() for row in rows))
        result = {
            'operator': operator, 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
            'cuda': torch.version.cuda, 'triton': triton.__version__, 'files': files,
            'benchmark_sha256': native.sha256_file(Path(__file__)),
            'native_harness_sha256': native.sha256_file(Path(native.__file__)) if operator in UNARY else None,
            'flaggems': {'revision': revision, 'tree': tree, 'entry': f'flag_gems.{module_name}.{symbol}',
                         'codegen': codegen,
                         'file': str(entry_source.relative_to(checkout)), 'sha256': native.sha256_file(entry_source)},
            'timing_boundary': ('paired CUDA events; restore original input before each call, outside timing'
                                if operator in UNARY else 'interleaved CUDA-event full calls including all adapters'),
            'full_passed': full, 'timed_cases': len(ratios), 'timing_total': len(timing),
            'speedup': geometric_mean(ratios) if ratios else None,
            'correctness': checks, 'contract': contract, 'timing': timing,
        }
        (args.output / f'{operator}.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(f'{operator}: {len(ratios)}/{len(timing)} timed, full_passed={full}, speedup={result["speedup"]}', flush=True)


if __name__ == '__main__':
    main()
