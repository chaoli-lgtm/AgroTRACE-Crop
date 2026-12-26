# Rebuild the Windows release

Use Windows x64 with .NET Framework 4.8, its C# compiler, WiX Toolset 3.14.1 binaries and a 64-bit CPython 3.11 build environment. Use a clean working directory with short paths. The build does not publish or install the MSI.

1. Obtain the official Python 3.11.9 Windows x64 embeddable ZIP and WiX 3.14.1 binaries. Extract them into `runtime` and `wix` respectively, alongside the source folder. Use a dedicated, empty runtime. The release used the following SHA-256 values.

| Archive | SHA-256 |
|---|---|
| python-3.11.9-embed-amd64.zip | 009D6BF7E3B2DDCA3D784FA09F90FE54336D5B60F0E0F305C37F400BF83CFD3B |
| wix314-binaries.zip | 6AC824E1642D6F7277D0ED7EA09411A508F6116BA6FAE0AA5F2C7DAA2FF43D31 |

2. Run these commands from the source root in PowerShell.

```powershell
py -3.11 -m pip install wheel setuptools pillow markdown-it-py
py -3.11 -m pip wheel --no-deps --wheel-dir ..\release .
py -3.11 -m pip install -r packaging/windows/runtime.txt --only-binary=:all: --no-compile --target ..\runtime\Lib\site-packages
@("python311.zip",".","Lib\site-packages","import site") | Set-Content -Encoding ascii ..\runtime\python311._pth
py -3.11 packaging/windows/build.py --runtime ..\runtime --wheel ..\release\agrotrace_crop-1.0.0-py3-none-any.whl --wix ..\wix --work ..\desktop-build --output ..\release
```

3. Check the portable application's demo and installer in a clean environment. The installer is per user. Release 1.0.0 has no publisher signature. No web service, API key, Python on PATH or GPU is needed for the packaged workflows.

The embedded Python license is in `runtime/LICENSE.txt`. Python dependencies include their individual license files under `runtime/Lib/site-packages`. The optional training dependencies are separate. Build tools are not redistributed with the application.

