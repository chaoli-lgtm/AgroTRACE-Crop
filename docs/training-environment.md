# Optional training environment

The Windows application and the standard Python installation can run the supplied models, inspect the synthetic lookup table and adapt the LAI regression head. Use a separate Python environment to generate new PROSAIL spectra or train the full network. Leave the installed Windows application unchanged.

## Verified Windows CPU setup

Run these PowerShell commands from the extracted source directory containing `pyproject.toml`. Use 64-bit Python 3.11. The installation downloads PyTorch and the other dependencies once. The tests run offline on synthetic data.

```powershell
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --upgrade pip
& $python -m pip install ".[training,test]" "torch==2.4.1" "prosail==2.0.5" "numpy==1.26.4" "scipy==1.13.1" "pandas==2.2.3" "tifffile==2024.9.20" "numba==0.58.1" "llvmlite==0.41.1"
& $python -m pip check
& $python -m pytest -v tests/test_retrieval.py
```

All six retrieval tests should pass. Check that `test_small_simulation` and `test_torch_parity_and_refit` ran. The first generates spectra and screens a small library. The second compares PyTorch and NumPy predictions, runs a single epoch of pretraining and exercises model selection and refitting. The short run checks implementation and installation. It does not retrain the published ensemble.

For other platforms, install `".[training,test]"` in a fresh virtual environment with compatible wheels and run the same tests. The version pins above describe the tested Windows environment. Record the resolved versions and random seeds with any new calibration. See [LAI retrieval](retrieval.md) for the simulation and training workflow.
