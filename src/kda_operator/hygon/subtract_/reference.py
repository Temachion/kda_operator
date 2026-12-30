"""Independent PyTorch correctness reference and input builder for ``subtract_``.

This is the *correctness oracle* only (never the performance denominator; see
``baseline.py``).  It mirrors the frozen delivered contract's ``subtract_``
input generation (``contracts/oracle.py`` / ``references/pytorch/oracle.py``):

* ``torch.randn`` on a CPU generator seeded with the case seed, moved to the
  target device and cast to the case dtype (float16 / bfloat16 / float32);
* ``B`` is an independent draw from the same generator after ``A`` (the frozen
  oracle builds ``A = random(shape)`` then ``B = random(shape)``);
* special inputs: when ``special`` is set and ``numel >= 7`` the first seven
  logical elements of ``A`` are overwritten with
  ``[0., -0., nan, inf, -inf, -1., 1.]``;
* strided inputs: when ``strided`` is set the tensor is rebuilt as the logical
  view ``base[..., 0]`` of a fresh ``(*shape, 2)`` backing storage, so the
  logical elements are interleaved with a one-element gap per row/dimension.

``run(A, B, *, alpha=1)`` performs the in-place subtraction
``A <- A - alpha * B`` with the target PyTorch operator
``torch.ops.aten.sub_(A, B, alpha=alpha)`` and returns the same tensor object
(the mutated input alias), exactly like ``A.sub_(B, alpha=alpha)`` in the
delivered oracle.
"""
import torch

REFERENCE_DEVICE = "target"
OPERATOR = "subtract_"


def _random(shape, gen, device, dtype):
    return torch.randn(shape, generator=gen).to(device=device, dtype=dtype)


def gen_inputs(ctx, device):
    """Build the inputs ``A`` and ``B`` of a frozen contract case on ``device``."""
    spec = ctx["inputs"]["spec"]
    dtype = getattr(torch, spec["dtype"])
    gen = torch.Generator().manual_seed(ctx.get("seed", 0))
    a = _random(spec["shape"], gen, device, dtype)
    if spec.get("special") and a.numel() >= 7:
        edge = [0.0, -0.0, float("nan"), float("inf"), float("-inf"), -1.0, 1.0]
        a.flatten()[:7] = torch.tensor(edge, dtype=dtype, device=device)
    if spec.get("strided"):
        base = torch.empty((*a.shape, 2), dtype=dtype, device=device)
        base[..., 0] = a
        a = base[..., 0]
    b = _random(spec["shape"], gen, device, dtype)
    if spec.get("strided"):
        base_b = torch.empty((*b.shape, 2), dtype=dtype, device=device)
        base_b[..., 0] = b
        b = base_b[..., 0]
    return dict(A=a, B=b)


def run(A, B, *, alpha=1):
    """In-place subtraction through the target PyTorch operator (returns ``A``)."""
    return torch.ops.aten.sub_(A, B, alpha=alpha)
