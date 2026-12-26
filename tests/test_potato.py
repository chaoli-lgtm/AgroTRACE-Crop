"""Regression and physical consistency checks using artificial data only."""
import json
import unittest

import numpy as np
import pandas as pd

from agrotrace_crop.potato import calibrate, frozen_parameters, predict, synthetic


class PotatoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v, cls.w = synthetic("highland")
        cls.pred = predict(cls.v, cls.w)

    def test_dry_matter_balance_and_synthetic_reference(self):
        p = self.pred
        self.assertTrue(p.rue.between(0, 6).all())
        self.assertTrue(p.hi.between(0, 1).all())
        np.testing.assert_allclose(p.tuber, p.biomass * p.hi)
        np.testing.assert_allclose(p.aipar, p.interval_ipar.groupby(p["plot"]).cumsum())
        expected = (p.rue * p.interval_ipar).groupby(p["plot"]).cumsum()
        np.testing.assert_allclose(p.biomass, expected)
        np.testing.assert_allclose(
            p[["biomass", "tuber", "aipar"]].iloc[-1],
            [1108.67131624, 794.40180384, 417.59462548], atol=1e-6, rtol=0,
        )

    def test_thermal_time_and_label_free_prediction(self):
        fresh = self.v.drop(columns=["thermal_time", "observed_biomass", "observed_tuber"])
        run = predict(fresh, self.w)
        cols = ["thermal_time", "rue", "hi", "biomass", "tuber"]
        np.testing.assert_allclose(run[cols], self.pred[cols], atol=1e-9)
        shuffled = fresh.sample(frac=1, random_state=4)
        result = predict(shuffled, self.w)
        np.testing.assert_allclose(result.tuber, run.loc[shuffled.index, "tuber"])

    def test_interception_includes_visit_excludes_emergence(self):
        v = self.v.loc[self.v.stage.eq("TI")].head(1).copy()
        v["emergence"] = v.date - pd.Timedelta(days=1)
        v["lai"] = 2.
        v["thermal_time"] = 19.
        daily = self.w.loc[self.w.date.eq(v.date.iloc[0])].assign(par=8.)
        z = predict(v, daily)
        self.assertAlmostEqual(z.aipar.iloc[0], 8 * (1 - np.exp(-1)))

    def test_dynamic_and_fixed_processes(self):
        p = self.pred
        fixed_rue, fixed_hi = frozen_parameters()["constant"]
        for config in ("CC", "DC", "CD", "DD"):
            x = predict(self.v, self.w, configuration=config)
            np.testing.assert_allclose(x.rue, fixed_rue if config[0] == "C" else p.rue)
            np.testing.assert_allclose(x.hi, fixed_hi if config[1] == "C" else p.hi)
        for modules in ("", "SR", "SG", "RG", "SRG"):
            x = predict(self.v, self.w, modules=modules)
            rue = p.rue_base.copy()
            if "S" in modules:
                rue *= np.exp(-2 * p.senescence)
            if "R" in modules:
                rue /= 1 + .375 * p.photothermal_load
            if "G" in modules:
                rue *= 1 + .5 * p.expansion
            np.testing.assert_allclose(x.rue, rue.clip(0, 6))

    def test_roots_and_mask(self):
        rootless = predict(self.v, self.w, exclude_roots=True)
        self.assertTrue((rootless.biomass < self.pred.biomass).all())
        np.testing.assert_allclose(self.pred.tuber, rootless.tuber)
        np.testing.assert_allclose(rootless.tuber, rootless.hi * rootless.biomass)
        flagged = self.v.assign(tuber_eligible=self.v.stage.ne("VG"))
        masked = predict(flagged, self.w)
        self.assertTrue(masked.tuber.isna().equals(self.v.stage.eq("VG")))
        np.testing.assert_allclose(masked.biomass, self.pred.biomass)

    def test_source_calibration_and_serialization(self):
        fit = calibrate(*synthetic("temperate"))
        p = predict(self.v, self.w, parameters=json.loads(json.dumps(fit)))
        self.assertTrue(np.isfinite(p.tuber).all())
        for j in range(1, 7):
            bank = frozen_parameters("loo" + str(j))
            self.assertEqual(len(bank["hi"]), 3)
        copy = frozen_parameters()
        copy["rue"][0] = 0.
        self.assertNotEqual(frozen_parameters()["rue"][0], 0.)

    def test_fail_fast(self):
        with self.assertRaisesRegex(ValueError, "Missing daily PAR"):
            predict(self.v, self.w.iloc[2:])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            predict(pd.concat([self.v, self.v.iloc[:1]]), self.w)
        with self.assertRaisesRegex(ValueError, "one TI"):
            predict(self.v.loc[self.v.stage.ne("TI")], self.w)
        with self.assertRaisesRegex(ValueError, "NIR"):
            predict(self.v.assign(nir=75.), self.w)
        with self.assertRaisesRegex(ValueError, "Modules"):
            predict(self.v, self.w, modules="ZZ")


if __name__ == "__main__":
    unittest.main()

