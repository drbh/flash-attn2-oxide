# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "apache-tvm-ffi>=0.1.12",
#     "kernels>=0.16.0",
#     "numpy>=2.5.1",
#     "torch>=2.13.0",
# ]
# ///
from pathlib import Path

import torch
from kernels import get_local_kernel

mod = get_local_kernel(Path(__file__).parent / ".." / "result")
q = torch.randn(1, 16, 2, 64, device="cuda", dtype=torch.float16)
k = torch.randn(1, 16, 2, 64, device="cuda", dtype=torch.float16)
v = torch.randn(1, 16, 2, 64, device="cuda", dtype=torch.float16)
out, lse = mod.fwd(q, k, v, None, None, False, -1, -1, 0.0)
torch.cuda.synchronize()
print(out.shape, lse.shape)
