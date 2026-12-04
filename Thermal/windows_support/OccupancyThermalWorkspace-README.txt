Occupancy Thermal Workspace — Windows desktop edition

Version 1.2.1 — self-contained public edition

Run OccupancyThermalWorkspace.exe on 64-bit Windows. Python, the current
workspace UI, v5 model and tracking modules are bundled.
There is no repository clone, browser tab or separate Lepton companion to set up.

Simulator: import a local thermal capture folder; no prerecorded captures are included.
Launcher: plug in an identified PureThermal/Lepton and click Connect Lepton.
The integrated webcam and generic/default camera are never fallback inputs.
Native discovery uses both the product name and the official PureThermal USB
hardware ID. Refresh USB devices shows the recognized camera before connecting.
Native thermal input uses the existing TLinear 0.01 kelvin/count contract.
Frames containing invalid zero absolute-temperature counts are discarded;
startup retries them, and a persistent invalid stream times out.

Recording: save the recording ZIP before closing the application. User captures
and native camera frames stay on the device. The original website is unchanged.

Everything needed by the app is embedded in this one EXE: Python, the fixed
Microsoft WebView2 renderer, ONNX v5 weights, and the interface/tracker.
No prerecorded captures are bundled in the public edition.
No separate browser runtime, Python installation, companion, model download or
internet connection is needed for replay or USB capture. Standard Windows OS
components are required. The EXE extracts its own resources to a temporary
folder and launches its own bundled renderer processes; no outside helper app
or weights are used. Free disk space is needed for temporary extraction.

The fixed browser runtime is bundled instead of automatically updating. Future
security/runtime updates therefore require a rebuilt desktop release.

The full runtime is stored using lossless LZMA2 compression to reduce the EXE
size without removing browser files or changing the model weights.
The first launch extracts the portable application's bundled files and can take
a little longer. This is an unsigned research executable; Windows may show an
unknown-publisher prompt. Third-party licenses are included inside the bundle.

Source: public workspace version 13, commit
1e3134309c11c6a581081e0015cdc2a200dc4fff
https://occupancy-thermal-workspace.adeptllama25.chatgpt.site

PowerShell launch after delivery to the requested C: folder:
    cd C:\Downloads
    .\OccupancyThermalWorkspace.exe

The accompanying Windows build/test reports describe the exact executable,
checks and limitations. A successful software test is not an occupancy-accuracy
benchmark or an independent thermometry calibration.
