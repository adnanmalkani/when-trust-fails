"""iot_fl package: federated intrusion detection on Edge-IIoTset and TON_IoT.

NNPACK is disabled on import. Copied from fltrust_pt/fltrust_pt/__init__.py @ b216a91: on this
Mac's PyTorch build, NNPACK's CPU convolution backward gave wrong gradients. The MLPs used here have no convolutions, so
NNPACK is not exercised, but the guard is kept so every repo in this project runs with the same backend settings.

FLTRUST_PT_ALLOW_NNPACK=1 leaves NNPACK on (same variable as fltrust_pt); never set it for real runs.
"""
import os

import torch

if os.environ.get('FLTRUST_PT_ALLOW_NNPACK') != '1':
    torch.backends.nnpack.set_flags(False)


def nnpack_enabled():
    return bool(torch._C._get_nnpack_enabled())
