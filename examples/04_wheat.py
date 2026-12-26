"""Compare the frozen and adapted heads on a synthetic, independent yield trial."""

from agrotrace_crop import wheat


def main():
    visits, weather = wheat.synthetic()
    print("Synthetic wheat trial. Errors demonstrate workflow only.")
    indices = wheat.spectral_features(visits)
    print("Indices computed from bands", indices.head(3).round(4).to_string(index=False))
    for name in ["S1", "S2"]:
        scores = wheat.evaluate(visits, weather, scenario=name)
        print(name, scores[["agb_rmse", "grain_rmse", "grain_r2"]].round(3).to_string(index=False))
    prediction = wheat.predict(visits, weather, scenario="S2")
    print(prediction.dropna(subset=["grain_pred"]).round(3).to_string(index=False))

    # Test how much the spatial signal matters, holding plot IDs fixed.
    sensitivity = wheat.sensitivity(visits, weather, permutations=5)
    print(sensitivity[["scenario", "parameters", "aipar", "grain_rmse"]].round(3).to_string(index=False))

    # A fast example of adaptation to separate labels. Use the default
    # five repeats and five folds for the complete 25-subset procedure.
    calibration = wheat.synthetic_lai()
    lai, oof = wheat.adapt_local(calibration, visits, repeats=1, folds=2)
    print("Local adaptation subsets:", len(lai), "held-out LAI records:", len(oof))
    local = wheat.predict(visits, weather, lai=lai)
    print(local.dropna(subset=["grain_pred"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

