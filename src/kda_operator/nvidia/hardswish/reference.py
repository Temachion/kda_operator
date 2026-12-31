"""Independent PyTorch correctness reference and input builder for ``hardswish``.

This file is the *correctness oracle* only (never the performance denominator;
see ``baseline.py``).  It mirrors the frozen delivered contract's ``hardswish``
input generation (``contracts/oracle.py`` / ``references/pytorch/oracle.py``):

* ``torch.randn`` on a CPU generator seeded with the case seed, moved to the
  target device and cast to the case dtype (float16 / bfloat16 / float32).
  ``hardswish`` is not in the oracle's positive-input operator set, so the raw
  ``randn`` draw is used (no ``abs() + 0.05``);
* special inputs: when ``special`` is set and ``numel >= 7`` the first seven
  logical elements are overwritten with
  ``[0., -0., nan, inf, -inf, -1., 1.]``;
* strided inputs: when ``strided`` is set the tensor is rebuilt as the logical
  view ``base[..., 0]`` of a fresh ``(*shape, 2)`` backing storage, so the
  logical elements are interleaved with a one-element gap per row/dimension.

``run(x)`` performs the target out-of-place ``F.hardswish(x)`` call and returns
a new tensor with the same shape/dtype/device as ``x`` (the input is not
mutated; the output does not alias the input).  This is the same entry as the
delivered oracle's ``return F.hardswish(kwargs['x'])``.
"""
import torch
import torch.nn.functional as F

REFERENCE_DEVICE = "target"
OPERATOR = "hardswish"


def gen_inputs(ctx, device):
    """Build the single input ``x`` of a frozen contract case on ``device``."""
    spec = ctx["inputs"]["spec"]
    dtype = getattr(torch, spec["dtype"])
    gen = torch.Generator().manual_seed(ctx.get("seed", 0))
    # The delivered oracle passes positive=False for ``hardswish`` (it is not
    # in the {log2_, log10_, xlogy_scalar_tensor, special_xlogy_} set), so the
    # generator draw is the plain ``torch.randn(shape)`` before the cast.
    x = torch.randn(spec["shape"], generator=gen).to(device=device, dtype=dtype)
    if spec.get("special") and x.numel() >= 7:
        edge = [0.0, -0.0, float("nan"), float("inf"), float("-inf"), -1.0, 1.0]
        x.flatten()[:7] = torch.tensor(edge, dtype=dtype, device=device)
    if spec.get("strided"):
        base = torch.empty((*x.shape, 2), dtype=dtype, device=device)
        base[..., 0] = x
        x = base[..., 0]
    return dict(x=x)


def run(x):
    """Out-of-place hardswish through the target PyTorch operator (returns a new tensor)."""
    return F.hardswish(x)
