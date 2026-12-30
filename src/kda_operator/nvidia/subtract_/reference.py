"""Independent PyTorch correctness reference and input builder for ``subtract_``.

This file is the *correctness oracle* only (never the performance denominator;
see ``baseline.py``).  It mirrors the frozen delivered contract's ``subtract_``
input generation (``contracts/oracle.py`` / ``references/pytorch/oracle.py``):

* ``torch.randn`` on a CPU generator seeded with the case seed, moved to the
  target device and cast to the case dtype (float16 / bfloat16 / float32) for
  ``A``; ``B`` is a second ``torch.randn`` draw of the same shape from the same
  generator, and ``alpha`` is the frozen scalar ``0.5``;
* special inputs: when ``special`` is set and ``numel >= 7`` the first seven
  logical elements of ``A`` are overwritten with
  ``[0., -0., nan, inf, -inf, -1., 1.]``;
* strided inputs: when ``strided`` is set the tensor ``A`` (and ``B``) is
  rebuilt as the logical view ``base[..., 0]`` of a fresh ``(*shape, 2)``
  backing storage, so the logical elements are interleaved with a one-element
  gap per row/dimension.

``run(A, B, *, alpha=1)`` performs the in-place subtraction with the target
PyTorch operator ``A.sub_(B, alpha=alpha)`` (the delivered oracle's
``kwargs['A'].sub_(kwargs['B'], alpha=kwargs['alpha'])`` entry) and returns the
same tensor object (the mutated ``A`` alias); ``B`` is read-only.
"""
import torch

REFERENCE_DEVICE = "target"
OPERATOR = "subtract_"


def gen_inputs(ctx, device):
    """Build the ``A``/``B`` inputs (and ``alpha``) of a frozen contract case."""
    spec = ctx["inputs"]["spec"]
    dtype = getattr(torch, spec["dtype"])
    gen = torch.Generator().manual_seed(ctx.get("seed", 0))

    def random(shape, positive=False):
        x = torch.randn(shape, generator=gen)
        if positive:
            x = x.abs() + 0.05
        return x.to(device=device, dtype=dtype)

    x = random(spec["shape"])
    if spec.get("special") and x.numel() >= 7:
        edge = [0.0, -0.0, float("nan"), float("inf"), float("-inf"), -1.0, 1.0]
        x.flatten()[:7] = torch.tensor(edge, dtype=dtype, device=device)
    if spec.get("strided"):
        base = torch.empty((*x.shape, 2), dtype=dtype, device=device)
        base[..., 0] = x
        x = base[..., 0]
    return dict(A=x, B=random(spec["shape"]), alpha=0.5)


def run(A, B, *, alpha=1):
    """In-place subtraction through the target PyTorch operator (returns ``A``)."""
    return A.sub_(B, alpha=alpha)
