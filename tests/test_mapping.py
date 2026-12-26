"""End-to-end GeoTIFF tests with an artificial field and a temporary folder."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import tifffile

from agrotrace_crop.mapping import demo, lai_map, potato_maps
from agrotrace_crop.potato import predict


class MappingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.folder = root = Path(cls.temp.name)
        cls.paths = demo(root)
        cls.schedule = pd.read_csv(root / "schedule.csv")
        cls.schedule["path"] = [root / p for p in cls.schedule.path]
        cls.weather = pd.read_csv(root / "weather.csv")

    def test_georeferencing_and_temporal_support(self):
        with tifffile.TiffFile(self.paths[0]) as source, tifffile.TiffFile(self.paths[-1]) as result:
            self.assertEqual(source.geotiff_metadata, result.geotiff_metadata)
            self.assertEqual(int(result.geotiff_metadata["ProjectedCSTypeGeoKey"]), 32650)
            self.assertEqual(float(result.pages[0].tags[42113].value), -9999.)
            tuber = result.asarray()
        self.assertEqual((tuber > 0).sum(), 194)
        self.assertGreater(tifffile.imread(self.paths[7])[1, 3], 0)
        self.assertEqual(tuber[1, 3], -9999.)
        ix = tuber > 0
        hi, mass = [tifffile.imread(self.folder / name) for name in ("hi.tif", "biomass.tif")]
        np.testing.assert_allclose(hi[ix] * mass[ix], tuber[ix], rtol=2e-7)

    def test_field_mean_and_last_date_match_one_unblocked_field(self):
        # Compare the blocked raster calculation with one table of all eligible pixels.
        tuber = tifffile.imread(self.paths[-1])
        keep = tuber > 0
        records = []
        for i, row in self.schedule.iterrows():
            nir = tifffile.imread(row.path)[:, :, 4]
            lai = tifffile.imread(self.paths[7 + i])
            records.append(pd.DataFrame(dict(row), index=range(keep.sum())).assign(
                plot=np.arange(keep.sum()), lai=lai[keep], nir=nir[keep]))
        table = pd.concat(records, ignore_index=True)
        out = predict(table, self.weather)
        np.testing.assert_allclose(out.loc[out.stage.eq("M"), "tuber"], tuber[keep], rtol=2e-7)

    def test_single_date_mask(self):
        mask = np.zeros((12, 20), dtype=bool)
        mask[2:6, 2:6] = True
        path = lai_map(self.paths[0], self.folder / "single.tif", mask=mask, model="hebei")
        lai = tifffile.imread(path)
        self.assertTrue(np.array_equal(lai > 0, mask))

    def test_misaligned_grid_is_rejected(self):
        shifted = self.folder / "shifted.tif"
        with tifffile.TiffFile(self.paths[0]) as src:
            pixels = src.asarray()
            keys = src.pages[0].tags[34735].value
        tags = [(34735, "H", len(keys), keys), (33550, "d", 3, (1., 1., 0.)),
                (33922, "d", 6, (0., 0., 0., 499999., 4200000., 0.))]
        tifffile.imwrite(shifted, pixels, planarconfig="contig", photometric="minisblack",
                         metadata=None, extratags=tags)
        schedule = self.schedule.copy()
        schedule.at[1, "path"] = shifted
        with self.assertRaisesRegex(ValueError, "Grid mismatch"):
            potato_maps(schedule, self.weather, self.folder / "test")


if __name__ == "__main__":
    unittest.main()

