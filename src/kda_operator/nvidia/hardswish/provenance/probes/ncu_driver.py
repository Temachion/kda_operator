"""One-launch driver for the ncu hardswish triage capture (informational).

Mirrors the kernel-design ncu-triage driver pattern: a couple of warmup calls
outside profiling, then one target launch that ncu replays.
"""
import torch
import torch.nn.functional as F

x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
for _ in range(2):
    F.hardswish(x)
torch.cuda.synchronize()
F.hardswish(x)
torch.cuda.synchronize()
