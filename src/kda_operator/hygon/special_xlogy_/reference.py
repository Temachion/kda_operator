"""Independent PyTorch correctness reference and input builder for ``special_xlogy_``.

This is the *correctness oracle* only (never the performance denominator; see
``baseline.py``).  It mirrors the frozen delivered contract's ``special_xlogy_``
input generation (``contracts/oracle.py`` / ``references/pytorch/oracle.py``):

* ``A`` is drawn on a CPU generator seeded with the case seed as
  ``abs(randn(shape)) + 0.05`` (strictly positive) and cast to the case dtype
  (float16 / bfloat16 / float32);
* special inputs: when ``special`` is set and ``numel >= 7`` the first seven
  logical elements of ``A`` are overwritten with
  ``[0., -0., nan, inf, -inf, -1., 1.]``;
* strided inputs: when ``strided`` is set ``A`` is rebuilt as the logical view
  ``base[..., 0]`` of a fresh ``(*shape, 2)`` backing storage (one-element gap
  per row/dimension).  As in the delivered oracle, ``B`` is *not* strided: it
  is a contiguous tensor of the same shape drawn after ``A`` from the same
  generator as ``abs(randn(shape)) + 0.05``;
* ``B`` is therefore always strictly positive in the frozen official cases
  (``>= 0.05``); broader special values for ``B`` are exercised by the
  evaluator's supplementary/contract checks, not by this generator.

``run(A, B)`` performs the in-place ``A <- xlogy(A, B)`` with the target
PyTorch operator ``A.xlogy_(B)`` (the delivered oracle entry) and returns the
mutated input alias.
"""
import torch

REFERENCE_DEVICE = "target"
OPERATOR = "special_xlogy_"


def gen_inputs(ctx, device):
    """Build the inputs ``A`` and ``B`` of a frozen contract case on ``device``."""
    spec = ctx["inputs"]["spec"]
    dtype = getattr(torch, spec["dtype"])
    gen = torch.Generator().manual_seed(ctx.get("seed", 0))

    def random(shape, positive=False):
        x = torch.randn(shape, generator=gen)
        if positive:
            x = x.abs() + 0.05
        return x.to(device=device, dtype=dtype)

    a = random(spec["shape"], OPERATOR in {"special_xlogy_"})
    if spec.get("special") and a.numel() >= 7:
        edge = [0.0, -0.0, float("nan"), float("inf"), float("-inf"), -1.0, 1.0]
        a.flatten()[:7] = torch.tensor(edge, dtype=dtype, device=device)
    if spec.get("strided"):
        base = torch.empty((*a.shape, 2), dtype=dtype, device=device)
        base[..., 0] = a
        a = base[..., 0]
    b = random(spec["shape"], True)
    return dict(A=a, B=b)


def run(A, B):
    """In-place xlogy through the target PyTorch operator (returns ``A``)."""
    return A.xlogy_(B)
