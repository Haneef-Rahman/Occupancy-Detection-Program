# Fly Gate Baseline

A native Windows reviewer for recorded Lepton thermal captures. Add independently reviewed occupancy counts, head-and-shoulders boxes, visibility notes and equipment regions. Optional CUDA replay shows how the existing thermal detector and tracker feed a fly-connectome-derived review gate. The reviewer saves labels locally as you work.

## Start reviewing

Use Python 3.12 for Windows with Tkinter. From the repository root, run the following in PowerShell. Point the pack command at one or more of your local capture folders, in review order.

```powershell
cd Thermal\windows_support\fly-gate-baseline
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\prepare.py pack .\workspace\thermal-training-v1 'C:\path\to\capture_20261210_120000'
.\.venv\Scripts\python.exe .\review_captures.py .\workspace\thermal-training-v1
```

A capture needs `manifest.csv` with `file` and ISO-format `timestamp` columns, plus an `npy\` directory containing finite 160 × 120 float32 Celsius frames. The importer preserves recorded timestamps and pixel values. It packs each recording as a memory-mapped array. Edit `workspace\thermal-training-v1\training-order.txt` to change the capture-menu order. Saved labels live under that dataset's `annotations\` directory.

## Supervise a capture

1. Play or scrub the thermal image. Mark the start and end of an interval with a stable visible count, enter the number, and select **Save count**. Begin a new interval where a person enters or exits. Use zero for confirmed empty scenes.
2. Select **Mark uncertain** for time spans where occlusion, a thermal jump or missing frames make the count ambiguous. Add a short note if useful. Those spans can supply temporal context without a count label.
3. On selected frames around transitions and difficult cases, draw a tight head-and-shoulders box around each visible person. Select **Confirm all people boxed** when every person in the saved count has a corresponding box. A frame can retain a confirmed count if a box is ambiguous.
4. Mark hot screens, printers, laptops and similar equipment separately. For a fixed camera and object, select the interval and draw its box once. Label any person who appears in front of it independently.

## Add CUDA replay and brain activity

The review controls work from the packed recordings. The optional diagnostics need the public FlyWire inputs and a CUDA-enabled PyTorch installation. Install PyTorch for your Windows/NVIDIA combination using the [official selector](https://pytorch.org/get-started/locally/), using `.venv\Scripts\python.exe -m pip` in the install command. Then install Ultralytics and prepare the baseline assets.

```powershell
.\.venv\Scripts\python.exe -m pip install ultralytics==8.4.125
.\.venv\Scripts\python.exe .\prepare.py assets .\workspace --anatomy
.\.venv\Scripts\python.exe .\cuda_replay.py `
  .\workspace\thermal-training-v1 .\workspace\graph `
  .\workspace\results-v0\fly_gate.npz ..\.. .\workspace\review-replay-v5
.\.venv\Scripts\python.exe .\review_captures.py .\workspace\thermal-training-v1
```

The asset preparation downloads the pinned, checksummed author and FlyWire tables, builds the selected graph, and trains the reproducible synthetic v0 policy. The anatomy option fetches the skeletons for the selected root IDs and displays them with 1 µm spatial simplification. The CUDA replay uses `Thermal/models/v5/best.pt` and the repository's existing Precise/Faster K tracker. YOLO inference runs on the NVIDIA GPU. The Kalman tracker runs on the CPU. Replay results are cached for scrubbing.

**Brain view** shows the 0–1 review score, the keep-or-review decision, and simulated activity histories for the optic lobe, MeTu1, TuBu08 and ER4d. Orbit the reconstructed neurites, select a stage, or use X/Y/Z sections with adjustable thickness. The score is an uncalibrated synthetic baseline on real recordings. The activity and score are diagnostics while you create independent labels. Real-data training requires those labels and measured second-look outcomes.

## Data and attribution

This package contains source and setup instructions. Captures, human labels, replay caches, model checkpoints and downloaded anatomy are generated or supplied locally. Code follows the [repository license](../../../LICENSE). Downloaded data have their own terms. Consult the [FlyWire release and citation guidelines](https://join.flywire.ai/guidelines), which identify the public release as CC BY-NC 4.0.

- Connectome and morphology. [FlyWire FAFB v783](https://codex.flywire.ai/) · [Dorkenwald et al., Nature 2024](https://doi.org/10.1038/s41586-024-07558-y) · [Public skeleton metadata](https://storage.googleapis.com/flywire_v141_m783/skeletons_mip_1/info)
- Neuron classifications and visual pathway. [Matsliah et al., Nature 2024](https://doi.org/10.1038/s41586-024-07981-1) · [Garner et al., Nature 2024](https://doi.org/10.1038/s41586-024-07967-z)
