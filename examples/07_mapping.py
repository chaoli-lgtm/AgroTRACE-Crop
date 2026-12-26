"""Run the GeoTIFF example. Use --out maps to retain the generated files."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import tifffile

from agrotrace_crop.mapping import demo


def run(folder):
    paths = demo(folder)
    with tifffile.TiffFile(paths[-1]) as src:
        values = src.asarray()
        nodata = float(src.pages[0].tags[42113].value)
        good = values[values != nodata]
        epsg = int(src.geotiff_metadata["ProjectedCSTypeGeoKey"])
    print(f"Synthetic field | grid {values.shape} | EPSG {epsg}")
    print(f"Valid trajectories {len(good)} | mean tuber dry matter {good.mean():.2f} g/m2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Keep the artificial rasters and maps here.")
    options = parser.parse_args()
    if options.out:
        run(options.out)
        print(f"Saved outputs in {options.out.resolve()}")
    else:
        with TemporaryDirectory() as temp:
            run(temp)

