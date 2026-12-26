"""Co-registered, reflectance-calibrated GeoTIFFs to field-scale potato maps."""
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from .potato import predict, synthetic
from .retrieval import predict_lai

_GEO = {33550: "d", 33922: "d", 34264: "d", 34735: "H", 34736: "d", 34737: "s"}
_NODATA = -9999.0


def _read(path, grid=None, *, mask=False):
    with tifffile.TiffFile(path) as f:
        page = f.pages[0]
        tags = {key: page.tags[key].value for key in _GEO if key in page.tags}
        if 34735 not in tags or (34264 not in tags and not {33550, 33922} <= tags.keys()):
            raise ValueError(f"Missing GeoTIFF CRS or transform in {path}")
        if 274 in page.tags and page.tags[274].value != 1:
            raise ValueError("Reorient images to top-left origin before mapping.")
        spatial = (page.imagelength, page.imagewidth), tags
        if grid is not None and grid != spatial:
            raise ValueError("Grid mismatch. Align image shape, CRS, origin and transform first.")
        if page.samplesperpixel != (1 if mask else 5):
            raise ValueError("Expected one mask band or five reflectance bands on one TIFF page.")
        image = page.asarray()
        if page.planarconfig == 2 and not mask:
            image = np.moveaxis(image, 0, -1)
        good = np.isfinite(image)
        if 42113 in page.tags:
            good &= image != float(page.tags[42113].value)
        if mask:
            return good & (image != 0)
        return image, good.all(axis=-1), spatial


def _write(path, image, tags, label):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    geotags = [(k, _GEO[k], 0 if isinstance(v, str) else np.size(v), v) for k, v in tags.items()]
    geotags.append((42113, "s", 0, "-9999", False))
    options = {"planarconfig": "contig"} if image.ndim == 3 else {}
    tifffile.imwrite(path, np.where(np.isfinite(image), image, _NODATA).astype("float32"),
                     photometric="minisblack", metadata=None, extratags=geotags,
                     description=label, compression="deflate", **options)
    return path


def _retrieve(path, grid, scale, model, mask):
    data, valid, grid = _read(path, grid)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Use a positive multiplier to convert values to reflectance fractions.")
    if mask is not None:
        area = _read(mask, grid, mask=True) if isinstance(mask, (str, Path)) else np.asarray(mask)
        if area.shape != valid.shape or area.dtype.kind != "b":
            raise ValueError("Use a matching boolean mask or a co-registered mask GeoTIFF.")
        valid &= area
    valid &= np.any(data != 0, axis=-1)
    if not valid.any():
        raise ValueError(f"No valid spectra inside the mask in {path}")
    lai = np.full(valid.shape, np.nan, dtype=np.float32)
    nir = lai.copy()
    # Batch the input extraction as well as inference to limit spectral memory.
    idx = np.flatnonzero(valid)
    for start in range(0, len(idx), 32768):
        pick = np.unravel_index(idx[start:start+32768], valid.shape)
        spectra = data[pick].astype(float) * scale
        lai[pick] = predict_lai(spectra, model=model)
        nir[pick] = spectra[:, 4]
    return lai, nir, grid


def lai_map(source, destination, *, model="joint", scale=1., mask=None):
    """Write a one-date LAI map. Nonpositive estimates and missing spectra become nodata."""
    if Path(source).resolve() == Path(destination).resolve():
        raise ValueError("Use a different destination for the output.")
    lai, _, grid = _retrieve(source, None, scale, model, mask)
    return _write(destination, np.where(lai > 0, lai, np.nan), grid[1], "LAI (m2/m2)")


def potato_maps(schedule, weather, output_dir, *, model="joint", parameters="shared",
                scale=1., mask=None, block_size=4096, field_mean=None, exclude_roots=False):
    """Write visit LAI and last-date AIPAR, RUE, HI, biomass and tuber GeoTIFFs.

    A single field must use the same grid for all dates. Common support requires
    a positive retrieved LAI at every visit. HI is centered across the field,
    never across individual prediction blocks. Paths are relative to the cwd.
    """
    required = ["experiment", "emergence", "date", "stage", "path"]
    if not set(required).issubset(schedule.columns) or schedule.empty:
        raise ValueError("Supply experiment, emergence, date, stage and path for every visit.")
    cols = required + (["thermal_time"] if "thermal_time" in schedule else [])
    dates = schedule[cols].copy()
    dates["date"] = pd.to_datetime(dates.date, format="%Y-%m-%d")
    if dates[required].isna().any().any() or dates.experiment.nunique() != 1 or dates.date.duplicated().any():
        raise ValueError("Map one experiment at a time with unique, complete visits.")
    dates = dates.sort_values("date").reset_index(drop=True)
    if not isinstance(block_size, int) or block_size < 1:
        raise ValueError("Use a positive integer block size.")
    folder = Path(output_dir)
    layers = {"aipar": "Cumulative intercepted PAR (MJ/m2)", "rue": "Interval RUE (g/MJ)",
              "hi": "Harvest index", "biomass": "Dry biomass (g/m2)", "tuber": "Tuber dry mass (g/m2)"}
    targets = [folder / f"lai_{date:%Y%m%d}.tif" for date in dates.date]
    targets += [folder / f"{name}.tif" for name in layers]
    if set(p.resolve() for p in targets) & {Path(p).resolve() for p in dates.path}:
        raise ValueError("Write the outputs to a separate folder.")
    grid = None
    all_lai, all_nir = [], []
    for src in dates.path:
        lai, nir, grid = _retrieve(src, grid, scale, model, mask)
        all_lai.append(lai)
        all_nir.append(nir)
    valid = np.ones(grid[0], bool)
    for x in all_lai:
        valid &= np.isfinite(x) & (x > 0)
    if not valid.any():
        raise ValueError("No common pixel has positive LAI at every visit.")
    means = ([x[valid].mean(dtype=float) for x in all_lai] if field_mean is None else field_mean)
    indices = np.flatnonzero(valid)
    final = {k: np.full(grid[0], np.nan, np.float32) for k in layers}
    n = len(dates)
    template = dates.drop(columns="path")
    for start in range(0, len(indices), block_size):
        take = indices[start:start+block_size]
        block = template.iloc[np.tile(np.arange(n), len(take))].reset_index(drop=True)
        block["plot"] = np.repeat(take, n)
        for key, maps in (("lai", all_lai), ("nir", all_nir)):
            block[key] = np.stack([x.flat[take] for x in maps], axis=1).ravel()
        out = predict(block, weather, parameters=parameters, field_mean=means,
                      exclude_roots=exclude_roots)
        for name in layers:
            final[name].flat[take] = out[name].to_numpy()[n-1::n]
    for dst, x in zip(targets, all_lai):
        _write(dst, np.where(x > 0, x, np.nan), grid[1], "LAI (m2/m2)")
    for dst, key in zip(targets[n:], layers):
        _write(dst, final[key], grid[1], layers[key])
    return targets


def demo(output_dir):
    """Create a fictitious 20 by 12 pixel field and run the full mapping example."""
    folder = Path(output_dir)
    v, w = synthetic("highland", n_plots=1)
    tags = {33550: (1., 1., 0.), 33922: (0., 0., 0., 500000., 4200000., 0.),
            34735: (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32650)}
    y, x = np.mgrid[:12, :20]
    gain = (1 + .05*np.sin(2*x) - .04*np.cos(y) + .005*x)[..., None]
    paths = []
    for i, row in enumerate(v[["blue", "green", "red", "red_edge", "nir"]].to_numpy()):
        scene = row * gain
        scene[(x == 0) | (x == 10) | (y == 0)] = np.nan
        if i == 3:
            scene[1:3, 3:5] = np.nan
        paths.append(_write(folder / f"synthetic_{i+1}.tif", scene, tags,
                            "Synthetic reflectance 450 560 650 730 840 nm"))
    schedule = v[["experiment", "date", "emergence", "stage", "thermal_time"]].copy()
    schedule["path"] = [p.name for p in paths]
    schedule.to_csv(folder / "schedule.csv", index=False)
    w.to_csv(folder / "weather.csv", index=False)
    schedule["path"] = paths
    return paths + [folder / "schedule.csv", folder / "weather.csv"] + potato_maps(
        schedule, w, folder, model="hebei", block_size=100)

