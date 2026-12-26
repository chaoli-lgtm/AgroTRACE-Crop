# Windows quick start

## Install and run

Use 64-bit Windows 10 or 11 with .NET Framework 4.8. Allow about 500 MB for installed files and additional space for results. The per-user MSI creates a Start menu shortcut. It does not add commands to the global PATH. The portable ZIP can be extracted into a short writable directory. Keep its contents together.

1. Compare the downloaded file's SHA-256 with the release manifest. This build is unsigned. Follow your organization's software policy.
2. Install the MSI or extract the portable ZIP. Start **AgroTRACE-Crop**.
3. Choose **Run the complete offline demo** and press **Run workflow**. Allow a few moments for the first run.
4. Click **Open results**. Each run has its own folder under Documents by default. Open `regional.csv`, `wheat_comparison.csv` and `custom_crop.csv` first.
5. Select **Transfer to a new potato region** and click **Use synthetic files** to see the input structure. For an original study, browse to your own files instead.
6. Choose **Create CSV templates** to export empty CSV headers alongside synthetic samples. Replace all example records. Keep weather dates continuous.

## Check the wheat inputs

The default combines NDVI and standard NDRE, calculated from the reflectance bands. Leave the legacy checkbox unchecked for current results. For **Predict winter wheat yield**, **Adapt wheat LAI locally** or **Assess wheat LAI sensitivity**, inspect the columns of wheat_features.csv and the chosen mode in wheat_settings.json.

## Command line

From PowerShell in the portable or installed application directory, run

```powershell
.\agrotrace.cmd --version
.\agrotrace.cmd demo --out "$HOME\AgroTRACE-example"
.\agrotrace.cmd regional --help
```

The default installation directory is `%LOCALAPPDATA%\AgroTRACE-Crop`. Windows builds use an isolated Python runtime. They do not require a Python installation, internet connection or GPU. The command in the Python package is `agrotrace`. Use `.\agrotrace.cmd` in its place for the Windows edition. An independent Python environment is needed for interactive notebooks and full network training.

## Typical problems

- A missing runtime or DLL after extraction usually means only part of the ZIP was copied. Extract the full archive to a short directory.
- For empty or implausible results, confirm reflectance fractions, PAR units and dates. Positive grain labels belong at maturity. Keep every visit for a given wheat plot in the same partition.
- For maps, run the complete demo first. Select the generated `maps/schedule.csv` and `maps/weather.csv`. Use a new output folder. All visits must be co-registered.
- Uninstall via Windows Settings, Apps. The portable folder can be removed independently. Results outside the installation directory are retained.

## Privacy

All workflows run locally. The program has no telemetry, online activation or data upload. Choose a local results directory outside shared or synchronized locations when working with confidential data.

