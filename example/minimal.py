# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "apache-tvm-ffi>=0.1.12",
#     "kernels>=0.16.0",
#     "numpy>=2.5.1",
#     "torch>=2.13.0",
# ]
# ///
import torch
from kernels import get_kernel

flash_attn = get_kernel("drbh/flash-attn2-oxide", version=1, trust_remote_code=True)

q = torch.randn(1, 16, 2, 64, device="cuda", dtype=torch.float16)
k = torch.randn(1, 16, 2, 64, device="cuda", dtype=torch.float16)
v = torch.randn(1, 16, 2, 64, device="cuda", dtype=torch.float16)
out, lse = flash_attn.fwd(q, k, v, None, None, False, -1, -1, 0.0)
torch.cuda.synchronize()
print(out.shape, lse.shape)
