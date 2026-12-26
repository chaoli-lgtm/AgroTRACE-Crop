"""Reference checks on synthetic observations. No field measurements needed."""
from importlib.util import find_spec
import unittest

import numpy as np
from agrotrace_crop.retrieval import (
    adapt_head, encode, load_state, predict_lai, regress, simulation, spectral_coverage,
)
from agrotrace_crop.retrieval.prosail import BOUNDS, build_lut, sample_parameters, select_simulations


X = np.array([
    [.042, .073, .049, .192, .281],
    [.028, .054, .031, .209, .388],
    [.016, .042, .019, .227, .541],
    [.037, .082, .050, .237, .353]
])


class RetrievalTests(unittest.TestCase):
    def test_regional_ensembles(self):
        expected = {
            "joint": [1.41005304, 4.27286851, 5.32766557, 1.85385948],
            "zhejiang": [1.34327796, 4.70946717, 5.13483477, 1.82625508],
            "hebei": [1.42267051, 3.7878058, 5.90001595, 1.75131178],
            "chongqing": [1.52951413, 4.37641823, 5.08140814, 1.70885658],
        }
        for model, truth in expected.items():
            np.testing.assert_allclose(predict_lai(X, model, batch_size=3), truth, atol=3e-5)
        w = load_state("joint", 3407)
        self.assertEqual(encode(X, w).shape, (4, 256))
        np.testing.assert_allclose(predict_lai(X, w), regress(encode(X, w), w))

    def test_inputs_and_screening(self):
        x, y = simulation()
        self.assertEqual(x.shape, (30000, 5))
        self.assertEqual(y.shape, (30000,))
        w = load_state("pretrained", 3408)
        np.testing.assert_allclose(w["x_mean"], x.mean(0))
        np.testing.assert_allclose(w["x_scale"], x.std(0))
        np.testing.assert_allclose(w["y_mean"], y.mean())
        np.testing.assert_allclose(w["y_scale"], y.std())
        self.assertEqual(spectral_coverage(x, x[:10])["median_distance"], 0)
        self.assertEqual(spectral_coverage(x, X)["inside_fraction"], 1.)
        for v in [X*100, X[:, :4], -X, X*np.nan, X[:0]]:
            with self.assertRaises(ValueError):
                predict_lai(v)
        with self.assertRaises(ValueError):
            predict_lai(X, "invalid")
        with self.assertRaises(ValueError):
            predict_lai(X, batch_size=0)

    def test_head_adaptation(self):
        original = load_state("joint", 3407)
        target = predict_lai(X, original) * .85
        fitted = adapt_head(X, target, model=original)
        self.assertEqual(len(fitted), 1)
        self.assertIs(original["skip.weight"], fitted[0]["skip.weight"])
        self.assertFalse(np.array_equal(original["fusion_head.0.weight"], fitted[0]["fusion_head.0.weight"]))
        self.assertLess(np.abs(predict_lai(X, fitted)-target).mean(), .1)
        with self.assertRaises(ValueError):
            adapt_head(X, [-1.]*4)

    def test_selection(self):
        for name, bounds in BOUNDS.items():
            p = sample_parameters(name, 12)
            self.assertTrue(((p >= bounds[0]) & (p <= bounds[1])).all())
        x, y = simulation()
        pools = np.split(np.column_stack((x[:300], y[:300])), 3)
        u, v = select_simulations(pools, X, random_per_pool=25, extra=35)
        self.assertEqual(u.shape, (185, 5))
        self.assertEqual(v.shape, (185,))
        self.assertTrue(set(map(tuple, x[:100])).issubset(set(map(tuple, u))))
        with self.assertRaises(ValueError):
            select_simulations(pools, X)

    @unittest.skipUnless(find_spec("prosail"), "Optional PROSAIL dependency")
    def test_small_simulation(self):
        x, y = build_lut(X, sizes=(8, 50, 60), random_per_pool=5, extra=8)
        self.assertEqual(x.shape, (26, 5))
        self.assertTrue((y > 0).all())

    @unittest.skipUnless(find_spec("torch"), "Optional PyTorch dependency")
    def test_torch_parity_and_refit(self):
        import torch
        from agrotrace_crop.retrieval.training import pretrain, select_and_refit, torch_model
        torch.set_num_threads(1)
        w = load_state("joint", 3409)
        net = torch_model(w)
        inp = torch.tensor((X-w["x_mean"])/w["x_scale"], dtype=torch.float32)
        with torch.no_grad():
            expected = net(inp).numpy().ravel()*w["y_scale"] + w["y_mean"]
        np.testing.assert_allclose(predict_lai(X, w), expected, atol=3e-5)
        x, y = simulation()
        initial = pretrain(x[:129], y[:129], epochs=1)
        fitted, chosen = select_and_refit(x[:24], y[:24], np.arange(24) >= 17,
                                          initial=initial, max_epochs=1)
        self.assertEqual(chosen["epochs"], 1)
        self.assertTrue(np.isfinite(predict_lai(X, fitted)).all())


if __name__ == "__main__":
    unittest.main()

