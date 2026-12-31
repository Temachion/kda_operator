"""Compare the frozen Triton candidate with an explicit cuDNN wgrad graph."""

import argparse
from functools import lru_cache
from importlib.metadata import version
import json
from pathlib import Path
from statistics import geometric_mean

import cudnn
import torch

from . import eval as frozen


class CudnnWgrad:
    @staticmethod
    @lru_cache(maxsize=32)
    def plan(device, dtype, x_shape, grad_shape, filter_shape, pads, strides, dilations):
        io_type = {
            torch.float16: cudnn.data_type.HALF,
            torch.bfloat16: cudnn.data_type.BFLOAT16,
            torch.float32: cudnn.data_type.FLOAT,
        }[dtype]
        graph = cudnn.pygraph(io_data_type=io_type, intermediate_data_type=cudnn.data_type.FLOAT,
                              compute_data_type=cudnn.data_type.FLOAT)

        def contiguous_strides(shape):
            _, c, d, h, w = shape
            return [c * d * h * w, d * h * w, h * w, w, 1]

        x = graph.tensor(name="x", dim=x_shape, stride=contiguous_strides(x_shape))
        grad = graph.tensor(name="dy", dim=grad_shape, stride=contiguous_strides(grad_shape))
        dw = graph.conv_wgrad(image=x, loss=grad, pre_padding=pads[::2], post_padding=pads[1::2],
                             stride=strides, dilation=dilations,
                             compute_data_type=cudnn.data_type.FLOAT)
        dw.set_output(True).set_dim(filter_shape).set_stride(contiguous_strides(filter_shape))
        graph.build([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        return graph, x, grad, dw

    def __call__(self, x, grad, strides, pads, dilations, groups=1, filter_size=None):
        with torch.cuda.device(x.device):
            graph, x_desc, grad_desc, dw = self.plan(
                x.device, x.dtype, tuple(x.shape), tuple(grad.shape), tuple(filter_size),
                tuple(pads), tuple(strides), tuple(dilations),
            )
            # The grouped-convolution count is inferred from input and filter channels.
            out = torch.empty(filter_size, device=x.device, dtype=x.dtype)
            workspace = torch.empty(graph.get_workspace_size(), device=x.device, dtype=torch.uint8)
            graph.execute({x_desc: x.contiguous(), grad_desc: grad.contiguous(), dw: out}, workspace)
            return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='new JSON file for the comparison')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('--output must not already exist')
    cases = frozen.load_cases()
    reference = frozen.load_reference()
    source = frozen.HERE / 'optimized.py'
    candidate = frozen.load_candidate(source)
    baseline = CudnnWgrad()
    correctness = []
    timing = []
    with torch.no_grad():
        for suite, specs in [('official', cases['cases']), ('supplementary', cases['supplementary'])]:
            for spec in specs:
                row = {'suite': suite, 'case_id': spec['case_id']}
                for name, implementation in [('cudnn', baseline), ('candidate', candidate)]:
                    _, check = next(frozen._run_cases([spec], suite, reference, implementation))
                    row[name] = bool(check.get('outputs_pass'))
                    if not row[name]:
                        row[name + '_failure'] = frozen._compact_fail(check, suite, spec['case_id'])
                correctness.append(row)
                print(row, flush=True)
        verified = {(row['suite'], row['case_id']) for row in correctness
                    if row['cudnn'] and row['candidate']}
        for spec in cases['cases']:
            cid = spec['case_id']
            if ('official', cid) not in verified:
                continue
            prep = frozen.prepare_case(spec, 'official', reference)
            inputs, attrs = prep['dev_inputs'], prep['attrs']
            backings = prep['dev_backings']
            pristine = [t.clone() for t in inputs]
            pristine_backings = [t.clone() for t in backings]

            def base_call():
                return frozen.call_candidate(baseline, inputs, attrs)

            def cand_call():
                return frozen.call_candidate(candidate, inputs, attrs)

            try:
                plan = frozen.plan_timing(frozen._pilot_ms(base_call)[0], frozen._pilot_ms(cand_call)[0])
                base_ms, cand_ms, samples = frozen.bench_interleaved(
                    base_call, cand_call, plan['iters_base'], plan['iters_cand'],
                    plan['warmup_base'], plan['warmup_cand'],
                )
                errors = frozen._input_mutation_errors(
                    inputs, backings, pristine, pristine_backings, prep['layout_info'],
                )
                if errors:
                    raise RuntimeError(f'timing mutated inputs: {errors}')
                row = {'case_id': cid, 'cudnn_ms': base_ms, 'candidate_ms': cand_ms,
                       'speedup': base_ms / cand_ms, 'plan': plan, 'samples_ms': samples}
            except RuntimeError as exc:
                row = {'case_id': cid, 'error': str(exc)}
            timing.append(row)
            print(row, flush=True)
    ratios = [row['speedup'] for row in timing if 'speedup' in row]
    full_passed = len(verified) == len(correctness) and len(ratios) == len(cases['cases'])
    result = {
        'baseline': 'cuDNN Graph API conv_wgrad, heuristic A + FALLBACK',
        'timing_boundary': 'interleaved CUDA-event full calls; layout conversion, output and workspace allocation included; graph planning excluded',
        'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
        'cudnn': cudnn.backend_version(), 'cudnn_frontend': version('nvidia-cudnn-frontend'),
        'files': {name: frozen.sha256_file(frozen.HERE / name) for name in
                  ('optimized.py', 'reference.py', 'cases.json', 'supplementary_cases.json',
                   'eval.py', 'benchmark_cudnn.py')},
        'full_passed': full_passed, 'timed_cases': len(ratios), 'timing_total': len(cases['cases']),
        'speedup': geometric_mean(ratios) if full_passed else None,
        'correctness': correctness, 'timing': timing,
    }
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    print(f"cuDNN: {len(ratios)}/{len(cases['cases'])} timed; speedup={result['speedup']}")
    return 0 if full_passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
