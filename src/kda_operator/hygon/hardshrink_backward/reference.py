"""Independent PyTorch correctness reference and input builder for ``hardshrink_backward``.

This is the *correctness oracle* only (never the performance denominator; see
``baseline.py``).  It mirrors the frozen delivered contract's
``hardshrink_backward`` input generation (``contracts/oracle.py``):

* ``torch.randn`` on a CPU generator seeded with the case seed, moved to the
  target device and cast to the case dtype (float16 / bfloat16 / float32);
* ``grad_out`` is a second independent ``torch.randn`` draw from the same CPU
  generator (no ``abs()+0.05`` adjustment: this operator is not in the
  ``positive`` set);
* special inputs: when ``special`` is set and ``numel >= 7`` the first seven
  logical elements of ``self_t`` are overwritten with
  ``[0., -0., nan, inf, -inf, -1., 1.]``  (the ``shape == [1]`` cases per dtype
  have ``numel == 1 < 7`` so the frozen oracle keeps finite randn values there);
* strided inputs: when ``strided`` is set the ``self_t`` tensor is rebuilt as the
  logical view ``base[..., 0]`` of a fresh ``(*shape, 2)`` backing storage;
  ``grad_out`` is always freshly drawn contiguous randn of the logical shape;
* ``lambd`` is fixed to ``0.5`` by the frozen case generator.

``gen_inputs(ctx, device)`` returns the same keyword mapping as the delivered
oracle: ``dict(grad_out=..., self_t=..., lambd=0.5)`` so ``run(**inputs)`` works
for reference, baselines and the candidate.

``run(grad_out, self_t, lambd=0.5)`` calls the target PyTorch operator
``torch.ops.aten.hardshrink_backward`` (ATen native CUDA/HIP kernel on the
target) and returns the freshly allocated gradient tensor.  Semantics
(verified against the target ATen kernel on DCU):

* ``out = grad_out`` where ``|self_t| > lambd`` (strict ``>``; ``|self_t| ==
  lambd`` is zero), and ``0.0`` where ``|self_t| <= lambd``;
* NaN / +inf / -inf in ``self_t`` pass the gradient through unchanged (the
  ``|x| <= lambd`` comparison is false for all three);
* the result is a freshly allocated dense contiguous tensor whose shape equals
  ``grad_out.shape``; neither input is mutated and the output does not alias
  either input.
"""
import torch

REFERENCE_DEVICE = "target"
OPERATOR = "hardshrink_backward"


def gen_inputs(ctx, device):
    """Build the keyword input mapping of a frozen contract case on ``device``."""
    spec = ctx["inputs"]["spec"]
    dtype = getattr(torch, spec["dtype"])
    gen = torch.Generator().manual_seed(ctx.get("seed", 0))

    def random(shape):
        return torch.randn(shape, generator=gen).to(device=device, dtype=dtype)

    self_t = random(spec["shape"])
    if spec.get("special") and self_t.numel() >= 7:
        edge = [0.0, -0.0, float("nan"), float("inf"), float("-inf"), -1.0, 1.0]
        self_t.flatten()[:7] = torch.tensor(edge, dtype=dtype, device=device)
    if spec.get("strided"):
        base = torch.empty((*self_t.shape, 2), dtype=dtype, device=device)
        base[..., 0] = self_t
        self_t = base[..., 0]
    grad_out = random(spec["shape"])
    return dict(grad_out=grad_out, self_t=self_t, lambd=0.5)


def run(grad_out, self_t, lambd=0.5):
    """Out-of-place hardshrink backward through the target PyTorch operator."""
    return torch.ops.aten.hardshrink_backward(grad_out, self_t, lambd)
