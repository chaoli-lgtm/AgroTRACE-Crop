"""CPU regression tests for the two independent synthetic trials."""

import unittest

import numpy as np
import pandas as pd

from agrotrace_crop import wheat


class WheatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.visits, cls.weather = wheat.synthetic()
        cls.lai = wheat.retrieve_lai(cls.visits, "S2")

    def test_correct_indices(self):
        x = self.visits.iloc[:3].copy()
        x["NDRE"] = -999.0
        x["NDVI"] = -999.0
        x.loc[:, ["nir", "red", "red_edge"]] = [.6, .2, .4]
        a = wheat.spectral_features(x, "nir")
        b = wheat.spectral_features(x, "ndre")
        np.testing.assert_allclose(a.ndvi, .5)
        np.testing.assert_allclose(a.nir, .6)
        np.testing.assert_allclose(b.ndre, .2)
        pd.testing.assert_frame_equal(wheat.spectral_features(x), b)
        np.testing.assert_allclose(b.ndvi, a.ndvi)
        with self.assertRaisesRegex(ValueError, "NDRE denominator"):
            wheat.spectral_features(x.assign(nir=0, red_edge=0), "ndre")
        with self.assertRaisesRegex(ValueError, "nir or ndre"):
            wheat.spectral_features(x, "unknown")

    def test_standardization_and_alternative(self):
        from agrotrace_crop.wheat.process import _prepare, _features, _scale, _scale_fit
        t = _prepare(self.visits, self.weather, "nir")
        _, _, x, v = _features(t, self.lai[0].reshape(-1, 7))
        for features in (x, v):
            doubled = features.copy()
            doubled[..., 2] *= 2
            np.testing.assert_allclose(_scale(features, _scale_fit(features[:17], "nir")),
                                       _scale(doubled, _scale_fit(doubled[:17])), atol=1e-14)
        base = wheat.predict(self.visits, self.weather, lai=self.lai, auxiliary="nir")
        alt = wheat.predict(self.visits, self.weather, lai=self.lai, auxiliary="ndre")
        pd.testing.assert_frame_equal(wheat.predict(self.visits, self.weather, lai=self.lai), alt)
        np.testing.assert_allclose(base.lai, alt.lai)
        np.testing.assert_allclose(base.aipar, alt.aipar)
        self.assertFalse(np.allclose(base.grain_pred.dropna(), alt.grain_pred.dropna()))
        self.assertTrue(np.isfinite(wheat.evaluate(self.visits, self.weather, auxiliary="ndre").grain_rmse).all())
        self.assertTrue(np.isfinite(wheat.sensitivity(self.visits, self.weather, auxiliary="ndre",
                        lai=self.lai[:1], permutations=1, changes=[]).grain_rmse).all())

    def test_ensembles(self):
        frozen = wheat.retrieve_lai(self.visits, "S1")
        self.assertEqual(frozen.shape, (1, 168))
        self.assertEqual(self.lai.shape, (25, 168))
        self.assertTrue(np.isfinite(self.lai).all())
        self.assertFalse(np.allclose(self.lai.mean(0), frozen[0]))
        self.assertFalse(np.allclose(self.lai[0], self.lai[1]))

    def test_holdout_and_row_order(self):
        a = wheat.predict(self.visits, self.weather, lai=self.lai)
        self.assertEqual(len(a), 49)
        self.assertEqual(a["grain_pred"].count(), 7)
        self.assertTrue(a["hi_pred"].dropna().between(0, 1).all())
        self.assertTrue((a.groupby("plot")["aipar"].diff().dropna() >= 0).all())
        shuffled = self.visits.sample(frac=1, random_state=841).copy()
        shuffled.loc[shuffled.split == "test", ["agb", "grain"]] = np.nan
        b = wheat.predict(shuffled, self.weather, lai=self.lai[:, shuffled.index])
        pd.testing.assert_frame_equal(a, b)
        self.assertTrue(set(a["plot"]).isdisjoint(self.visits.loc[self.visits.split == "train", "plot"]))

    def test_split_scores(self):
        scores = wheat.evaluate(self.visits, self.weather, lai=self.lai, n_splits=2)
        self.assertEqual(len(scores), 2)
        self.assertTrue(np.isfinite(scores.to_numpy()).all())
        self.assertAlmostEqual(scores.loc[0, "grain_rmse"], 69.488694, delta=0.03)

    def test_sensitivity(self):
        result = wheat.sensitivity(self.visits, self.weather, lai=self.lai[:2],
                                   permutations=2, changes=[-20, 20])
        r = result[result.parameters == "refit"].set_index("scenario")
        self.assertAlmostEqual(r.loc["S2", "aipar"], r.loc["S4", "aipar"], places=7)
        self.assertLess(r.loc["S5 -20%", "aipar"], r.loc["S2", "aipar"])
        self.assertGreater(r.loc["S5 +20%", "aipar"], r.loc["S2", "aipar"])

    def test_local_adaptation(self):
        labels = wheat.synthetic_lai()
        x, oof = wheat.adapt_local(labels, self.visits, repeats=1, folds=2)
        self.assertEqual(x.shape, (2, 168))
        self.assertTrue(np.isfinite(oof["lai_pred"]).all())
        self.assertEqual(len(oof), len(labels))
        self.assertTrue((oof.groupby("plot").size() == 8).all())
        self.assertEqual(wheat.predict(self.visits, self.weather, lai=x).grain_pred.count(), 7)

    def test_invalid_samples(self):
        with self.assertRaisesRegex(ValueError, "calendar|seven"):
            wheat.predict(self.visits.iloc[:-1], self.weather)
        with self.assertRaisesRegex(ValueError, "daily weather"):
            wheat.predict(self.visits, self.weather.drop(index=4))
        broken = self.visits.copy()
        broken.loc[0, "split"] = "test" if broken.loc[0, "split"] == "train" else "train"
        with self.assertRaisesRegex(ValueError, "same split"):
            wheat.predict(broken, self.weather)


if __name__ == "__main__":
    unittest.main()

