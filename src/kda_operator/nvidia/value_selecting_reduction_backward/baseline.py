"""Pinned FlagGems performance baseline: FlagGems ``value_selecting_reduction_backward``.

Provenance (pinned, do not edit):
  Repo    : https://github.com/FlagOpen/FlagGems
  Local checkout used:
            /home/songpl/orca/projects/kda/Ascend-Optimization/development/dependencies/third_party/FlagGems
  Files   : src/flag_gems/ops/value_selecting_reduction_backward.py
            (entry ``value_selecting_reduction_backward(grad, dim, indices, sizes,
            keepdim)``: ``grad.new_zeros(sizes)``, ``unsqueeze(dim)`` on grad and
            indices when ``keepdim`` is False, then ``scatter_(dim, indices, grad)``)
  Entry   : flag_gems.ops.value_selecting_reduction_backward.value_selecting_reduction_backward

The FlagGems package cannot be imported standalone in the evaluation venv
(its runtime registry needs optional dependencies such as sqlalchemy), so this
adapter is a verbatim inline of the FlagGems entry function.  The body matches
FlagGems exactly: the same ``new_zeros`` allocation, the same ``unsqueeze`` of
grad and indices when ``keepdim`` is False, and the same single
``scatter_(dim, indices, grad)`` call on the CUDA tensor.

The call boundary is a full call from Python that allocates the zero-filled
output and launches the scatter, i.e. the same scope as the candidate.
"""
import torch


def value_selecting_reduction_backward(
    grad: torch.Tensor,
    dim: int,
    indices: torch.Tensor,
    sizes,
    keepdim: bool,
) -> torch.Tensor:
    ndim = len(sizes)
    if dim < 0:
        dim = dim + ndim

    # Create output tensor filled with zeros (FlagGems: grad.new_zeros(sizes))
    result = grad.new_zeros(sizes)

    # If keepdim was False, unsqueeze grad and indices to match scatter shape
    if not keepdim:
        grad = grad.unsqueeze(dim)
        indices = indices.unsqueeze(dim)

    # Scatter the gradients to the positions indicated by indices
    result.scatter_(dim, indices, grad)
    return result


def run(grad, dim, indices, sizes, keepdim):
    return value_selecting_reduction_backward(grad, dim, indices, sizes, keepdim)
