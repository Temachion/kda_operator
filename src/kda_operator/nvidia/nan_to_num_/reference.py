"""Independent PyTorch correctness reference and input builder for ``nan_to_num_``.

This is the *correctness oracle* only (never the performance denominator; see
``baseline.py``).  It mirrors the frozen delivered contract's ``nan_to_num_``
input generation (``contracts/oracle.py``):

* ``torch.randn`` on a CPU generator seeded with the case seed, moved to the
  target device and cast to the case dtype (float16 / bfloat16 / float32);
* special inputs: when ``special`` is set and ``numel >= 7`` the first seven
  logical elements are overwritten with
  ``[0., -0., nan, inf, -inf, -1., 1.]``  (note: the three ``shape == [1]``
  cases per dtype have ``numel == 1 < 7`` so the frozen oracle skips this
  overwrite and those inputs are finite randn values);
* strided inputs: when ``strided`` is set the tensor is rebuilt as the logical
  view ``base[..., 0]`` of a fresh ``(*shape, 2)`` backing storage, so the
  logical elements are interleaved with a one-element gap per row/dimension.

``gen_inputs(ctx, device)`` returns the same keyword mapping as the delivered
oracle: ``dict(A=x, nan=0., posinf=None, neginf=None)`` so ``run(**inputs)``
works for reference, baselines and the candidate.

``run(A, nan=None, posinf=None, neginf=None)`` performs the in-place
replacement with the target PyTorch operator ``Tensor.nan_to_num_`` and returns
the same tensor object (the mutated input alias), exactly like
``A.nan_to_num_(nan, posinf, neginf)`` in the delivered oracle.  Semantics:

* ``nan is None``    -> NaN replaced by 0.0;
* ``posinf is None`` -> +inf replaced by ``finfo(dtype).max``;
* ``neginf is None`` -> -inf replaced by ``finfo(dtype).min``;
* every other value (including ``-0.0``) passes through bit-exactly, and an
  explicit ``neginf=-0.0`` keeps the negative-zero sign.
"""
import torch

REFERENCE_DEVICE = "target"
OPERATOR = "nan_to_num_"


def gen_inputs(ctx, device):
    """Build the keyword input mapping of a frozen contract case on ``device``."""
    spec = ctx["inputs"]["spec"]
    dtype = getattr(torch, spec["dtype"])
    gen = torch.Generator().manual_seed(ctx.get("seed", 0))
    x = torch.randn(spec["shape"], generator=gen).to(device=device, dtype=dtype)
    if spec.get("special") and x.numel() >= 7:
        edge = [0.0, -0.0, float("nan"), float("inf"), float("-inf"), -1.0, 1.0]
        x.flatten()[:7] = torch.tensor(edge, dtype=dtype, device=device)
    if spec.get("strided"):
        base = torch.empty((*x.shape, 2), dtype=dtype, device=device)
        base[..., 0] = x
        x = base[..., 0]
    return dict(A=x, nan=0.0, posinf=None, neginf=None)


def run(A, nan=None, posinf=None, neginf=None):
    """In-place nan_to_num through the target PyTorch operator (returns ``A``)."""
    return A.nan_to_num_(nan, posinf, neginf)
