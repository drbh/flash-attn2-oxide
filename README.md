# flash-attn2-oxide

FlashAttention-2 forward pass implemented with cuda-oxide and exposed through TVM FFI for local `kernels` loading from Python.

## Kernel Hub

You can find the kernel on [Kernel Hub](https://huggingface.co/kernels/drbh/flash-attn2-oxide) and install it via the [kernels](https://github.com/huggingface/kernels) library.

```python
import torch
from kernels import get_kernel

flash_attn = get_kernel("drbh/flash-attn2-oxide", version=1, trust_remote_code=True)

q = torch.randn(1, 16, 2, 64, device="cuda", dtype=torch.float16)
k = torch.randn(1, 16, 2, 64, device="cuda", dtype=torch.float16)
v = torch.randn(1, 16, 2, 64, device="cuda", dtype=torch.float16)
out, lse = flash_attn.fwd(q, k, v, None, None, False, -1, -1, 0.0)
```

Or run the standalone example directly:

```bash
uv run example/minimal.py
```

To confirm the output matches the reference [kernels-community/flash-attn2](https://huggingface.co/kernels-community/flash-attn2) kernel:

```bash
uv run example/compare.py
```

## Local development

```bash
uv run tests/minimal.py
```

```python
from pathlib import Path
import torch
from kernels import get_local_kernel

mod = get_local_kernel(Path("result"))
q = torch.randn(1, 16, 2, 64, device="cuda", dtype=torch.float16)
k = torch.randn(1, 16, 2, 64, device="cuda", dtype=torch.float16)
v = torch.randn(1, 16, 2, 64, device="cuda", dtype=torch.float16)
out, lse = mod.fwd(q, k, v, None, None, False, -1, -1, 0.0)
```

## How to build

the following nix command will build the redistributable package for `tvm-ffi01-cu130-x86_64-linux` and then the test files should be able to find the built kernel in the `result` folder.

```bash
nix build '.#redistributable."tvm-ffi01-cu130-x86_64-linux"' -L --print-out-paths
```