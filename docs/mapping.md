# Turn a five-band flight series into potato maps

Start with an artificial field. The first command generates registered imagery and estimates LAI, intercepted radiation, conversion, allocation and dry matter. The second shows how to repeat the calculation from its CSV files.

```sh
python examples/07_mapping.py --out demo_field
agrotrace map --input demo_field/schedule.csv --weather demo_field/weather.csv --model hebei --out mapped
```

Open `mapped/tuber.tif` with a GIS. In the demo, 194 of the 240 cells have a usable five-visit trajectory. The gap in the fourth image also appears in the final map. Coordinates are artificial. The `hebei` checkpoint is used for demonstration. For deployment at a new site, start with `joint` and test the model under your own conditions.

## Prepare images and the schedule

1. Radiometrically calibrate the five bands and register every visit to the same projected grid. Use a single GeoTIFF per visit, one page with five sample channels, either interleaved or planar. Order the bands as blue (450), green (560), red (650), red edge (730) and NIR (840 nm). Export uncompressed or Deflate-compressed TIFFs without a predictor for maximum compatibility. Separate single-band files must first be stacked in a GIS.
2. Supply reflectance fractions. If the sensor stores reflectance multiplied by 10,000, append `--scale 0.0001` to the map command. Digital counts require calibration first. Out-of-range reflectance values are rejected.
3. Create `schedule.csv` with one experiment and one row per image. CLI image paths are relative to this CSV. The Python API instead accepts paths relative to the working directory or absolute paths. Provide the daily [weather table](potato.md) for the same experiment.

```csv
experiment,date,emergence,stage,path
field_A,2040-06-12,2040-06-01,VG,flight_01.tif
field_A,2040-06-24,2040-06-01,TI,flight_02.tif
field_A,2040-07-09,2040-06-01,TB I,flight_03.tif
field_A,2040-07-22,2040-06-01,TB II,flight_04.tif
field_A,2040-08-05,2040-06-01,M,flight_05.tif
```

If the schedule includes `thermal_time`, its accumulated degree days override temperatures from the weather table. Match spatial dimensions, CRS, pixel size and origin before running. The reader checks GeoTIFF tags and does no resampling, atmospheric correction or registration.

## Restrict the analysis to a field

```python
from pathlib import Path
import pandas as pd
from agrotrace_crop.mapping import lai_map, potato_maps

root = Path("demo_field")
visits = pd.read_csv(root / "schedule.csv")
visits["path"] = visits.path.map(lambda p: root / p)
weather = pd.read_csv(root / "weather.csv")
lai_map(visits.path.iloc[0], "first_flight.tif", model="hebei")
maps = potato_maps(visits, weather, "mapped", model="hebei", block_size=4096)
print(maps[-1])
```

Pass `mask="peak_canopy.tif"` to either function to restrict processing to a fixed peak-canopy footprint. The mask must share the image grid. Nonzero, finite, non-nodata pixels define its interior. A matching Boolean array also works. A fixed footprint helps prevent different vegetation masks from being applied independently to consecutive flights. Supply valid late-season reflectance even where canopy cover has declined.

**Missing data.** A nodata or nonfinite value in any band, an all-zero spectrum or a nonpositive LAI estimate leaves the cell empty on that date. Final process maps use only cells with valid LAI at every visit. A peak mask cannot recover missing observations. No absent canopy is imputed and no value is copied forward from peak growth. Use an explicit field mask to exclude soil, roads and adjacent crops. LAI inference alone does not classify land cover.

## Interpret the layers

All products are single-band float32 GeoTIFFs with the input georeferencing and a nodata value of -9999. Use a fresh output directory since a rerun replaces like-named products.

| File | Quantity |
|---|---|
| `lai_YYYYMMDD.tif` | LAI (m²/m²), independently valid on each flight |
| `aipar.tif` | Cumulative intercepted PAR up to the last visit (MJ/m²) |
| `rue.tif` | RUE in the last interval (g/MJ) |
| `hi.tif` | Harvest index at the last visit |
| `biomass.tif` | Total dry biomass at the last visit (g/m²) |
| `tuber.tif` | Tuber dry biomass at the last visit (g/m²) |

Interpret `tuber.tif` as final dry yield only when the last flight represents maturity. A conversion to fresh yield requires a separate dry matter fraction. Pixel predictions extrapolate a plot-scale model. Validate field aggregates before interpreting fine spatial variation.

Each output block uses the same LAI means for HI, calculated once per visit on the complete common footprint. To use plot-weighted reference means, provide one number per date in chronological order via `field_mean`. Changing `block_size` controls memory used by the process step. The reader retains LAI and NIR grids for all dates and loads one multiband image at a time. For very large scenes, crop to a field or aggregate to the intended grid before processing. When splitting a field externally, supply identical whole-field means to each tile.

