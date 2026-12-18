"""fltrust_pt package.

NNPACK is disabled on import. On this Mac's PyTorch build (no oneDNN, NNPACK on), CPU
convolutions with batch >= 16 go through NNPACK, whose backward pass gave conv bias gradients 30-60% off and conv
weight gradients ~0.6% off (forward accurate). Without NNPACK, PyTorch's default CPU convolution matches float64 to
~1e-7, and it was also faster here.

FLTRUST_PT_ALLOW_NNPACK=1 leaves NNPACK on. It exists only to demonstrate that the regression test
(tests/test_gradients_f64.py) and the run_fltrust.py startup self-check catch the bug. Never set it for real runs.
"""
import os

import torch

if os.environ.get('FLTRUST_PT_ALLOW_NNPACK') != '1':
    torch.backends.nnpack.set_flags(False)


def nnpack_enabled():
    return bool(torch._C._get_nnpack_enabled())
