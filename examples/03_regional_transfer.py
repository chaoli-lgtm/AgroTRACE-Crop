"""Transfer to a synthetic highland region without using local labels for fitting."""
import numpy as np

from agrotrace_crop.potato import calibrate, predict, synthetic
from agrotrace_crop.retrieval import predict_lai

BANDS = ["blue", "green", "red", "red_edge", "nir"]  # 450, 560, 650, 730, 840 nm


def main():
    # The source-only fit is optional. Use "shared" to deploy the published fit.
    source, source_weather = synthetic("temperate")
    fitted = calibrate(source, source_weather)

    # Withhold all plots and dates from the other region. Supply calendar dates,
    # crop stages, thermal time, reflectance fractions and a daily PAR history.
    target, weather = synthetic("highland", seed=331)
    fields = ["experiment", "plot", "date", "emergence", "stage", "thermal_time"] + BANDS
    inputs = target[fields].copy()
    print("Synthetic target | first two visits")
    print(inputs.head(2).round(3).to_string(index=False))

    # "hebei" names the LAI holdout, not a region used for field fine-tuning.
    inputs["lai"] = predict_lai(inputs[BANDS].to_numpy(), model="hebei")
    predictions = {
        "Frozen study coefficients": predict(inputs, weather, parameters="shared"),
        "Synthetic source fit": predict(inputs, weather, parameters=fitted),
    }
    first = predictions["Frozen study coefficients"]
    print("\nSynthetic highland predictions at maturity")
    print(first.loc[first.stage.eq("M"), ["plot", "lai", "aipar", "biomass", "hi", "tuber"]]
          .round(3).to_string(index=False))

    # Only now open the synthetic outcome column. Never choose coefficients,
    # corrections or checkpoints on the target scores.
    print("\nIllustrative tuber RMSE at maturity, synthetic labels only (g/m2)")
    mature = target.stage.eq("M")
    for label, result in predictions.items():
        error = result.loc[mature, "tuber"] - target.loc[mature, "observed_tuber"]
        print(f"{label:26s} {np.sqrt(np.mean(error ** 2)):.2f}")


if __name__ == "__main__":
    main()

