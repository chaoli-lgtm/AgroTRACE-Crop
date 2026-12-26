"""Follow one synthetic plot, then compare potato model components at maturity."""
from agrotrace_crop.potato import predict, synthetic


def main():
    # Use daily temperature instead of supplied cumulative thermal time here.
    visits, weather = synthetic("highland")
    inputs = visits.drop(columns=["thermal_time", "observed_biomass", "observed_tuber"])
    result = predict(inputs, weather)

    print("Synthetic plot P01 | PAR in MJ/m2, dry matter in g/m2")
    fields = ["date", "stage", "lai", "thermal_time", "aipar", "rue", "biomass", "hi", "tuber"]
    print(result.loc[result["plot"].eq("P01"), fields].round(3).to_string(index=False))

    print("\nMean tuber dry matter at maturity across all synthetic plots (g/m2)")
    print("First letter = RUE, second = HI. C = constant, D = dynamic.")
    for config in ("CC", "DC", "CD", "DD"):
        run = predict(inputs, weather, configuration=config)
        print(f"{config}     {run.loc[run.stage.eq('M'), 'tuber'].mean():7.2f}")

    print("\nChange from DD after omitting one RUE correction, with no refitting (g/m2)")
    mature = result.stage.eq("M")
    for omit, name in (("S", "Senescence"), ("R", "Photothermal load"), ("G", "Expansion")):
        run = predict(inputs, weather, modules="SRG".replace(omit, ""))
        delta = (run.tuber - result.tuber)[mature].mean()
        print(f"{name:20s} {delta:+7.2f}")


if __name__ == "__main__":
    main()

