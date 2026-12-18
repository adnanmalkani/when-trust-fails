"""Regression test for the NNPACK gradient bug: every gradient path must match float64.

Uses real FashionMNIST images from ../datasets (skipped if absent) because synthetic uniform-noise images barely
trigger the bug. Batch 32 for clients (>= 16, where PyTorch's CPU convolution switches to NNPACK) and 100 for the
server, as in real runs. Checked per parameter tensor, so the small conv-bias gradients (30-60% off under NNPACK)
cannot hide inside a global norm.

This test must FAIL with NNPACK on:  FLTRUST_PT_ALLOW_NNPACK=1 .venv/bin/python -m unittest tests.test_gradients_f64
and pass with the package default (NNPACK off).
"""
import copy
import unittest
from pathlib import Path

import torch

from fltrust_pt import nnpack_enabled
from fltrust_pt.clients import VmapClientGrads, flat_grad, loop_client_grads
from fltrust_pt.model import make_cnn, mxnet_xavier_init_

DATA = Path(__file__).resolve().parents[2] / 'datasets'
TOL = 1e-4          # whole gradient, relative L2
TENSOR_TOL = 1e-3   # per parameter tensor (float32 rounding reaches ~5e-5 on small bias tensors; NNPACK bug 2e-1+)


def load_batch():
    from torchvision.datasets import FashionMNIST
    ds = FashionMNIST(DATA, train=True, download=False)
    X = ds.data[:200].float().div(255).unsqueeze(1)
    return X, ds.targets[:200].long()


@unittest.skipUnless((DATA / 'FashionMNIST' / 'raw').exists(), 'FashionMNIST not in ../datasets')
class TestGradientsAgainstFloat64(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.X, cls.y = load_batch()
        cls.model = mxnet_xavier_init_(make_cnn())
        cls.m64 = copy.deepcopy(cls.model).double()
        cls.names = [n for n, _ in cls.model.named_parameters()]
        cls.sizes = [p.numel() for p in cls.model.parameters()]
        cls.mb = torch.stack([torch.arange(0, 32), torch.arange(32, 64), torch.arange(64, 96)])   # 3 clients x 32
        p64 = list(cls.m64.parameters())
        cls.U64 = torch.stack([flat_grad(cls.m64, p64, cls.X[i].double(), cls.y[i]) for i in cls.mb])
        cls.g064 = flat_grad(cls.m64, p64, cls.X[100:200].double(), cls.y[100:200])

    def assert_close(self, got, ref, label):
        errs = {}
        for name, g, r in zip(self.names, got.cpu().double().split(self.sizes, -1), ref.split(self.sizes, -1)):
            errs[name] = float((g - r).norm() / r.norm())
        worst = max(errs, key=errs.get)
        total = float((got.cpu().double() - ref).norm() / ref.norm())
        msg = '{} (NNPACK {}): total rel L2 {:.1e}, worst tensor {} {:.1e}; all: {}'.format(
            label, 'on' if nnpack_enabled() else 'off', total, worst, errs[worst],
            ', '.join('{} {:.0e}'.format(k, v) for k, v in errs.items()))
        self.assertLess(total, TOL, msg)
        self.assertLess(errs[worst], TENSOR_TOL, msg)

    def test_loop_cpu(self):
        p = list(self.model.parameters())
        self.assert_close(loop_client_grads(self.model, p, self.X, self.y, self.mb), self.U64, 'loop-cpu')

    def test_server_flat_grad_cpu_batch100(self):
        g0 = flat_grad(self.model, list(self.model.parameters()), self.X[100:200], self.y[100:200])
        self.assert_close(g0, self.g064, 'server flat_grad cpu')

    def test_vmap_cpu(self):
        self.assert_close(VmapClientGrads(self.model)(self.X, self.y, self.mb), self.U64, 'vmap-cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(), 'MPS not available')
    def test_vmap_mps(self):
        m = copy.deepcopy(self.model).to('mps')
        U = VmapClientGrads(m)(self.X.to('mps'), self.y.to('mps'), self.mb.to('mps'))
        self.assert_close(U, self.U64, 'vmap-mps')
        g0 = flat_grad(m, list(m.parameters()), self.X[100:200].to('mps'), self.y[100:200].to('mps'))
        self.assert_close(g0, self.g064, 'server flat_grad mps')


if __name__ == '__main__':
    unittest.main()
