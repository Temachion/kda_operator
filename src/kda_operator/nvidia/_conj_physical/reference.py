"""Independent PyTorch reference and input builder for ``_conj_physical``.

This file is the *correctness oracle* only (not the performance denominator).
It mirrors the frozen delivered contract's ``conj_physical`` input generation:

* float dtypes: ``torch.randn`` with the case seed;
* complex dtypes: ``torch.complex(randn, randn)`` with the case seed;
* optional last-two-axis transpose and optional lazy conjugate bit (``.conj()``);
* the operator is ``torch.ops.aten._conj_physical(input)``: it returns a fresh
  tensor (never aliasing the input), conjugates the *logical* value (so a set
  conjugate bit cancels the negation), clears the conjugate bit, and preserves
  the input layout for dense inputs while returning a contiguous output for
  non-dense (gappy/expanded) inputs.

The generated tensors are built on the target device exactly like the delivered
oracle's ``gen_inputs`` helper.
"""
import torch

REFERENCE_DEVICE = "target"
OPERATOR = "_conj_physical"


def gen_inputs(ctx, device):
    s = ctx["inputs"]["spec"]
    dtype = getattr(torch, s.get("dtype", "float32"))
    g = torch.Generator().manual_seed(ctx.get("seed", 0))
    shape = s["shape"]
    x = torch.randn(shape, generator=g).to(dtype=dtype, device=device)
    if dtype.is_complex:
        x = torch.complex(
            torch.randn(shape, generator=g),
            torch.randn(shape, generator=g),
        ).to(dtype=dtype, device=device)
    if s.get("transpose"):
        x = x.transpose(-1, -2)
    if s.get("conj"):
        x = x.conj()
    return dict(input=x)


def run(input):
    return torch.ops.aten._conj_physical(input)
