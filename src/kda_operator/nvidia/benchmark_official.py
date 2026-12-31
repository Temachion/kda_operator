"""Run source-bound NVIDIA library comparisons without changing frozen evaluators."""

import argparse
from functools import lru_cache
from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
from statistics import geometric_mean

import torch


class TensorRTRope:
    def __init__(self):
        import tensorrt as trt

        self.trt = trt
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.contexts = {}
        self.runtime = trt.Runtime(self.logger)

    @lru_cache(maxsize=64)
    def engine(self, device, q_shape, k_shape, cache_shape, interleaved):
        trt = self.trt
        builder = trt.Builder(self.logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        cos = network.add_input('cos', trt.float32, cache_shape)
        sin = network.add_input('sin', trt.float32, cache_shape)
        for name, shape in [('q', q_shape), ('k', k_shape)]:
            x = network.add_input(name, trt.float32, shape)
            layer = network.add_rotary_embedding(x, cos, sin, interleaved, 0)
            if layer is None:
                raise RuntimeError(f'TensorRT rejected {name} RoPE layer')
            out = layer.get_output(0)
            out.name = name + '_out'
            network.mark_output(out)
        config = builder.create_builder_config()
        config.clear_flag(trt.BuilderFlag.TF32)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError('TensorRT could not build the Q/K RoPE network')
        engine = self.runtime.deserialize_cuda_engine(plan)
        if engine is None:
            raise RuntimeError('TensorRT could not deserialize the Q/K RoPE engine')
        return engine

    def __call__(self, q, k, cos, sin, layout=0, rotaryMode='half'):
        if q.dtype == torch.float64:
            raise ValueError('TensorRT RotaryEmbedding does not support FP64')
        b, s = (q.shape[0], q.shape[1 if layout == 0 else 2])
        cache_shape = (b, s, q.shape[-1] // 2)
        q_view, k_view = (q.transpose(1, 2), k.transpose(1, 2)) if layout == 0 else (q, k)
        with torch.cuda.device(q.device):
            engine = self.engine(q.device, tuple(q_view.shape), tuple(k_view.shape),
                                 cache_shape, rotaryMode == 'interleaved')
            stream = torch.cuda.current_stream(q.device)
            key = (engine, stream.cuda_stream)
            context = self.contexts.get(key)
            if context is None:
                context = engine.create_execution_context()
                if context is None:
                    raise RuntimeError('TensorRT could not create a Q/K execution context')
                self.contexts[key] = context
            tensors = {
                'q': q_view.to(torch.float32).contiguous(),
                'k': k_view.to(torch.float32).contiguous(),
                'cos': cos.expand(cache_shape).to(torch.float32).contiguous(),
                'sin': sin.expand(cache_shape).to(torch.float32).contiguous(),
                'q_out': torch.empty(q_view.shape, device=q.device, dtype=torch.float32),
                'k_out': torch.empty(k_view.shape, device=q.device, dtype=torch.float32),
            }
            for name, tensor in tensors.items():
                if not context.set_tensor_address(name, tensor.data_ptr()):
                    raise RuntimeError(f'TensorRT rejected address for {name}')
                tensor.record_stream(stream)
            if not context.execute_async_v3(stream.cuda_stream):
                raise RuntimeError('TensorRT Q/K RoPE execution failed')
            outputs = (tensors['q_out'], tensors['k_out'])
            return tuple((y.transpose(1, 2) if layout == 0 else y).to(q.dtype).contiguous()
                         for y in outputs)


@lru_cache(maxsize=1)
def _te_forward():
    from importlib.metadata import distribution

    path = distribution('transformer-engine').locate_file(
        'transformer_engine/pytorch/triton/cross_entropy.py')
    spec = spec_from_file_location('official_te_cross_entropy', path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.cross_entropy_forward


def transformer_engine_loss(input, target, reduction='mean', ignore_index=-100):
    forward = _te_forward()

    if target.is_floating_point():
        raise ValueError('Transformer Engine parallel_cross_entropy requires hard labels')
    logits = input.movedim(1, -1).reshape(1, -1, input.shape[1])
    if logits.dtype == torch.float16:
        logits = logits.float()
    labels = target.reshape(1, -1).long()
    loss = forward(logits, labels, 0.0, False, None, ignore_index, False)[0].reshape(target.shape)
    if reduction != 'none':
        loss = loss.sum()
        if reduction == 'mean':
            loss = loss / labels.ne(ignore_index).sum()
    return loss.to(input.dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operator', choices=['apply_rotary_pos_emb', 'cross_entropy_loss'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('--output must not already exist')
    rope = args.operator == 'apply_rotary_pos_emb'

    if rope:
        from .apply_rotary_pos_emb import eval as frozen

        baseline = TensorRTRope()
        library = {'name': 'TensorRT IRotaryEmbeddingLayer', 'version': baseline.trt.__version__}
        boundary = 'Q and K in one engine; FP32 compute, conversions and allocation included; engine and context setup excluded'
    else:
        from .cross_entropy_loss import eval as frozen
        _te_forward()

        baseline = transformer_engine_loss
        library = {'name': 'Transformer Engine parallel_cross_entropy Triton forward',
                   'version': version('transformer-engine')}
        boundary = 'single GPU; layout, casts, ignored targets and reduction included'
    bindings = json.loads((frozen.HERE / 'score.json').read_text())['files']
    files = {name: frozen.sha256_file(frozen.HERE / name) for name in
             ('optimized.py', 'eval.py', 'reference.py', 'cases.json')}
    if any(digest != bindings[name] for name, digest in files.items()):
        raise RuntimeError('frozen benchmark inputs do not match score.json')
    cases = frozen.load_cases()
    reference = frozen.load_reference()
    candidate = frozen.load_candidate(frozen.HERE / 'optimized.py')
    checks, timing = [], []
    with torch.no_grad():
        for suite, specs in [('official', cases['cases']), ('supplementary', cases['supplementary'])]:
            for spec in specs:
                row = {'suite': suite, 'case_id': spec['case_id']}
                for name, operator in [('baseline', baseline), ('candidate', candidate)]:
                    check = (frozen._runtime_check_candidate(spec, reference, suite, operator)[0]
                             if rope else frozen.check_case(spec, reference, suite, operator))
                    row[name] = bool(check['outputs_pass'])
                    if not row[name]:
                        row[name + '_failure'] = {key: check.get(key) for key in ('error', 'outputs')}
                checks.append(row)
                print(suite, row['case_id'], row['baseline'], row['candidate'], flush=True)
        contract = {name: frozen.run_contract_checks(reference, operator)
                    for name, operator in [('baseline', baseline), ('candidate', candidate)]} if rope else {}
        verified = {r['case_id'] for r in checks if r['suite'] == 'official' and r['baseline'] and r['candidate']}
        for spec in cases['cases']:
            cid = spec['case_id']
            if cid not in verified:
                continue
            if rope:
                prep = frozen.prepare_case(spec, 'official', reference)
                inputs, attrs, backings = prep['dev_inputs'], prep['attrs'], prep['dev_backings']
            else:
                cpu, attrs, _ = frozen.generate_case_inputs(spec, 'official')
                inputs = [t.to(frozen.DEVICE) for t in cpu]
                backings = inputs
            originals = [t.clone() for t in inputs]
            original_backings = [t.clone() for t in backings] if rope else originals
            base_call = lambda: frozen.call_candidate(baseline, inputs, attrs)
            cand_call = lambda: frozen.call_candidate(candidate, inputs, attrs)
            try:
                if rope:
                    plan = frozen._plan_timing(frozen._pilot_ms(base_call), frozen._pilot_ms(cand_call))
                    base_ms, cand_ms, raw = frozen._bench_interleaved(base_call, cand_call, plan)
                    mutated = frozen._timing_mutation_errors(inputs, originals, backings, original_backings)
                else:
                    iters = frozen.timing_iters_for_numel(frozen.case_geometry(spec)['numel'])
                    base_ms, cand_ms, raw = frozen.bench_interleaved(base_call, cand_call, iters)
                    mutated = not all(frozen.inputs_unchanged(a, b) for a, b in zip(inputs, originals))
                if mutated or not all(math.isfinite(t) and t > 0 for t in (base_ms, cand_ms)):
                    raise RuntimeError('invalid timing or mutated inputs')
                timing.append({'case_id': cid, 'baseline_ms': base_ms, 'candidate_ms': cand_ms,
                               'speedup': base_ms / cand_ms, 'samples_ms': raw})
            except RuntimeError as exc:
                timing.append({'case_id': cid, 'error': str(exc)})
    ratios = [row['speedup'] for row in timing if 'speedup' in row]
    total = len(cases['cases'])
    full = (len(ratios) == total and all(r['baseline'] and r['candidate'] for r in checks)
            and all(row['passed'] for rows in contract.values() for row in rows))
    result = {'operator': args.operator, 'baseline': library, 'boundary': boundary,
              'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
              'files': files, 'benchmark_sha256': frozen.sha256_file(Path(__file__)),
              'full_passed': full, 'timed_cases': len(ratios), 'timing_total': total,
              'speedup': geometric_mean(ratios) if full else None,
              'subset_speedup': geometric_mean(ratios) if ratios else None,
              'correctness': checks, 'contract': contract, 'timing': timing}
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
    print(f'{args.operator}: {len(ratios)}/{total} timed; score={result["speedup"]}')
    return 0 if full else 1


if __name__ == '__main__':
    raise SystemExit(main())
