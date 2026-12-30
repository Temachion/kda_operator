"""Independent PyTorch correctness reference and input builder for ``log2_``.

This file is the *correctness oracle* only (never the performance denominator;
see ``baseline.py``).  It mirrors the frozen delivered contract's ``log2_``
input generation (``contracts/oracle.py`` / ``references/pytorch/oracle.py``):

* ``torch.randn`` on a CPU generator seeded with the case seed, moved to the
  target device and cast to the case dtype (float16 / bfloat16 / float32);
* ``log2_`` is a positive-domain operator in the delivered oracle: the random
  input is ``abs(randn) + 0.05`` so the random bulk is positive;
* special inputs: when ``special`` is set and ``numel >= 7`` the first seven
  logical elements are overwritten with
  ``[0., -0., nan, inf, -inf, -1., 1.]``;
* strided inputs: when ``strided`` is set the tensor is rebuilt as the logical
  view ``base[..., 0]`` of a fresh ``(*shape, 2)`` backing storage, so the
  logical elements are interleaved with a one-element gap per row/dimension.

``run(A)`` performs the in-place base-2 logarithm with the target PyTorch
operator ``A.log2_()`` (the delivered oracle's ``getattr(a, 'log2_')()`` entry)
and returns the same tensor object (the mutated input alias).
"""
import torch

REFERENCE_DEVICE = "target"
OPERATOR = "log2_"


def gen_inputs(ctx, device):
    """Build the single input ``A`` of a frozen contract case on ``device``."""
    spec = ctx["inputs"]["spec"]
    dtype = getattr(torch, spec["dtype"])
    gen = torch.Generator().manual_seed(ctx.get("seed", 0))
    x = torch.randn(spec["shape"], generator=gen)
    x = (x.abs() + 0.05).to(device=device, dtype=dtype)
    if spec.get("special") and x.numel() >= 7:
        edge = [0.0, -0.0, float("nan"), float("inf"), float("-inf"), -1.0, 1.0]
        x.flatten()[:7] = torch.tensor(edge, dtype=dtype, device=device)
    if spec.get("strided"):
        base = torch.empty((*x.shape, 2), dtype=dtype, device=device)
        base[..., 0] = x
        x = base[..., 0]
    return dict(A=x)


def run(A):
    """In-place base-2 logarithm through the target PyTorch operator."""
    return A.log2_()
