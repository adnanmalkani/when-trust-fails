"""Step B (vmap, MPS) unit tests on small synthetic data. No dataset, no training.

Run: .venv/bin/python -m unittest discover -s tests -v
"""
import unittest

import numpy as np
import torch

from fltrust_pt.aggregation import fedavg, fltrust
from fltrust_pt.attacks import trim_attack
from fltrust_pt.clients import VmapClientGrads, draw_minibatches, flat_grad, loop_client_grads
from fltrust_pt.model import make_cnn, mxnet_xavier_init_

HAS_MPS = torch.backends.mps.is_available()


def setup(n_clients=6, per_client=40, batch=8, seed=0):
    torch.manual_seed(seed)
    model = mxnet_xavier_init_(make_cnn())
    N = n_clients * per_client
    X, y = torch.rand(N, 1, 28, 28), torch.randint(0, 10, (N,))
    client_idx_t = [torch.arange(i * per_client, (i + 1) * per_client) for i in range(n_clients)]
    mb = draw_minibatches(np.random.RandomState(seed), client_idx_t, batch)
    return model, X, y, client_idx_t, mb


def rel_err(a, b):
    return float((a - b).abs().max() / b.abs().max())


class TestMinibatchStream(unittest.TestCase):
    def test_same_draws_as_step_a_loop(self):
        """draw_minibatches consumes the RNG exactly like Step A's per-client loop."""
        client_idx_t = [torch.arange(i * 50, i * 50 + 37 + i) for i in range(5)]
        rng_a, rng_b = np.random.RandomState(42), np.random.RandomState(42)
        step_a = [c[torch.from_numpy(rng_a.choice(len(c), size=8, replace=False))] for c in client_idx_t]
        step_b = draw_minibatches(rng_b, client_idx_t, 8)
        self.assertTrue(torch.equal(torch.stack(step_a), step_b))
        self.assertEqual(rng_a.random_sample(), rng_b.random_sample())   # RNG state identical afterwards


class TestVmapCPU(unittest.TestCase):
    def test_vmap_equals_loop(self):
        model, X, y, _, mb = setup()
        params = list(model.parameters())
        A = loop_client_grads(model, params, X, y, mb)
        B = VmapClientGrads(model)(X, y, mb)
        self.assertEqual(A.shape, B.shape)
        self.assertLess(rel_err(B, A), 1e-5)

    def test_rows_match_single_client_flat_grad(self):
        model, X, y, _, mb = setup()
        params = list(model.parameters())
        B = VmapClientGrads(model)(X, y, mb)
        for i in (0, 3):
            self.assertLess(rel_err(B[i], flat_grad(model, params, X[mb[i]], y[mb[i]])), 1e-5)

    def test_chunking_is_transparent(self):
        model, X, y, _, mb = setup()
        self.assertLess(rel_err(VmapClientGrads(model, 4)(X, y, mb), VmapClientGrads(model)(X, y, mb)), 1e-6)

    def test_follows_parameter_updates(self):
        """VmapClientGrads must read the current weights after vector_to_parameters replaces them."""
        from torch.nn.utils import parameters_to_vector, vector_to_parameters
        model, X, y, _, mb = setup()
        params = list(model.parameters())
        vg = VmapClientGrads(model)
        with torch.no_grad():
            vector_to_parameters(parameters_to_vector(params) * 0.5, params)
        self.assertLess(rel_err(vg(X, y, mb), loop_client_grads(model, params, X, y, mb)), 1e-5)


@unittest.skipUnless(HAS_MPS, 'MPS not available')
class TestMPS(unittest.TestCase):
    def test_vmap_mps_matches_loop_cpu(self):
        model, X, y, _, mb = setup()
        params = list(model.parameters())
        A = loop_client_grads(model, params, X, y, mb)
        model_m = mxnet_xavier_init_(make_cnn())
        model_m.load_state_dict(model.state_dict())
        model_m = model_m.to('mps')
        B = VmapClientGrads(model_m)(X.to('mps'), y.to('mps'), mb.to('mps')).cpu()
        self.assertLess(rel_err(B, A), 1e-4)
        cos = torch.nn.functional.cosine_similarity(A, B, dim=1)
        self.assertGreater(float(cos.min()), 1 - 1e-6)

    def test_trim_attack_same_noise_on_mps(self):
        rng = np.random.RandomState(1)
        U = torch.from_numpy(rng.randn(10, 300).astype(np.float32))
        g0 = torch.from_numpy(rng.randn(300).astype(np.float32))
        a = trim_attack(U, 3, server=g0, generator=torch.Generator().manual_seed(5))
        b = trim_attack(U.to('mps'), 3, server=g0.to('mps'), generator=torch.Generator().manual_seed(5)).cpu()
        self.assertLess(rel_err(b, a), 1e-6)

    def test_aggregators_on_mps(self):
        rng = np.random.RandomState(2)
        U = torch.from_numpy(rng.randn(20, 500).astype(np.float32))
        g0 = torch.from_numpy(rng.randn(500).astype(np.float32)) + U[5:].mean(0)
        ga, da = fltrust(U, g0)
        gb, db = fltrust(U.to('mps'), g0.to('mps'))
        self.assertLess(rel_err(gb.cpu(), ga), 1e-5)
        self.assertTrue(torch.equal(da['included'], db['included'].cpu()))
        n = torch.arange(1, 21)
        self.assertLess(rel_err(fedavg(U.to('mps'), n.to('mps'))[0].cpu(), fedavg(U, n)[0]), 1e-6)


if __name__ == '__main__':
    unittest.main()
