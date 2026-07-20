# flash-attn2-oxide

FlashAttention-2 forward pass implemented with cuda-oxide and exposed through TVM FFI for local `kernels` loading from Python.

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