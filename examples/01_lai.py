"""Estimate LAI from five reflectance bands. Every input here is synthetic."""
import numpy as np
from agrotrace_crop.retrieval import predict_lai, simulation, spectral_coverage


def main():
    # One row per flight, fractions in ascending wavelength order.
    x = np.array([
        [0.042, 0.073, 0.049, 0.192, 0.281],
        [0.028, 0.054, 0.031, 0.209, 0.388],
        [0.016, 0.042, 0.019, 0.227, 0.541],
        [0.037, 0.082, 0.050, 0.237, 0.353],
    ])
    reference, _ = simulation()
    coverage = spectral_coverage(reference, x)
    print("Input order: 450, 560, 650, 730, 840 nm")
    print(f"Inside the simulated band ranges: {coverage['inside_fraction']:.1%}")
    print(f"Median nearest-spectrum distance: {coverage['median_distance']:.3f}")
    # Apply a fixed model. The Hebei checkpoint was fitted without Hebei field LAI.
    estimates = predict_lai(x, model="hebei")
    for visit, value in enumerate(estimates, 1):
        print(f"Visit {visit}    LAI {value:.3f} m2/m2")


if __name__ == "__main__":
    main()

