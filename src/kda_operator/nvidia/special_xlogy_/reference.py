"""Independent PyTorch correctness reference and input builder for ``special_xlogy_``.

This file is the *correctness oracle* only (never the performance denominator;
see ``baseline.py``).  It mirrors the frozen delivered contract's
``special_xlogy_`` input generation (``contracts/oracle.py`` /
``references/pytorch/oracle.py``):

* ``torch.randn`` on a CPU generator seeded with the case seed, moved to the
  target device and cast to the case dtype (float16 / bfloat16 / float32).
  The delivered oracle includes ``special_xlogy_`` in its positive-input set
  (``x = random(s['shape'], OPERATOR in {'log2_', 'log10_',
  'xlogy_scalar_tensor', 'special_xlogy_'})``), so ``A`` is drawn through the
  same ``x.abs() + 0.05`` branch as ``B``;
* special inputs: when ``special`` is set and ``numel >= 7`` the first seven
  logical elements of ``A`` are overwritten with
  ``[0., -0., nan, inf, -inf, -1., 1.]``;
* strided inputs: when ``strided`` is set the tensor ``A`` is rebuilt as the
  logical view ``base[..., 0]`` of a fresh ``(*shape, 2)`` backing storage, so
  the logical elements are interleaved with a one-element gap; ``B`` is always
  a fresh contiguous ``random(shape, positive=True)`` tensor drawn from the
  same generator after ``A``'s ``torch.randn`` draw (the ``abs() + 0.05`` is
  applied after the draw, so the generator state seen by ``B`` is unchanged);
* ``A`` is mutated in place and its alias is returned; ``B`` is read-only.

``run(A, B)`` performs the in-place special xlogy with the target PyTorch
operator ``A.xlogy_(B)`` (the delivered oracle's
``kwargs['A'].xlogy_(kwargs['B'])`` entry) and returns the same tensor object
(the mutated ``A`` alias).  The special-value precedence is PyTorch's:
``y`` NaN -> NaN (even when ``x == 0``); else ``x == 0`` -> 0 (even when ``y``
is 0, +/-inf or negative); else ``x * log(y)``.
"""
import torch

REFERENCE_DEVICE = "target"
OPERATOR = "special_xlogy_"


def gen_inputs(ctx, device):
    """Build the ``A``/``B`` inputs of a frozen contract case on ``device``."""
    spec = ctx["inputs"]["spec"]
    dtype = getattr(torch, spec["dtype"])
    gen = torch.Generator().manual_seed(ctx.get("seed", 0))

    def random(shape, positive=False):
        x = torch.randn(shape, generator=gen)
        if positive:
            x = x.abs() + 0.05
        return x.to(device=device, dtype=dtype)

    # The delivered oracle passes positive=True for ``special_xlogy_`` (it is
    # in the ``{log2_, log10_, xlogy_scalar_tensor, special_xlogy_}`` set), so
    # ``A`` is ``(randn.abs() + 0.05).to(device, dtype)`` before the special
    # 7-value overwrite.
    a = random(spec["shape"], True)
    if spec.get("special") and a.numel() >= 7:
        edge = [0.0, -0.0, float("nan"), float("inf"), float("-inf"), -1.0, 1.0]
        a.flatten()[:7] = torch.tensor(edge, dtype=dtype, device=device)
    if spec.get("strided"):
        base = torch.empty((*a.shape, 2), dtype=dtype, device=device)
        base[..., 0] = a
        a = base[..., 0]
    return dict(A=a, B=random(spec["shape"], True))


def run(A, B):
    """In-place special xlogy through the target PyTorch operator (returns ``A``)."""
    return A.xlogy_(B)
