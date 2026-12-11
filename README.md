# Occupancy Detection Program

A privacy-oriented occupancy research platform using a radiometric thermal camera and mmWave radar. The objective is to detect and track people, maintain a temporally consistent scene estimate, and eventually produce structured descriptions and reasoning **locally**, without relying on RGB video in deployment.

[Open the public thermal workspace](https://occupancy-thermal-workspace.adeptllama25.chatgpt.site/) · [Download the Windows desktop release](https://github.com/Haneef-Rahman/Occupancy-Detection-Program/releases/tag/thermal-windows-v1.2.1) · [Thermal model v5](Thermal/models/v5/best.pt)

![Thermal simulator running a real saved recording](docs/current/web-simulator.png)

*Actual browser workspace, replaying capture 100844 with the thermal v5 detector, Faster K, occupancy history and heat diagnostics. The plotted counts are model outputs, not annotated ground truth.*

## 1. System status

| Subsystem | Current state |
|---|---|
| Thermal perception | Radiometric Lepton capture, YOLO26n v5 head-and-shoulder detector, confidence scores and occupancy tracking |
| Temporal tracking | Precise K and Faster K; automatic or manually selected policy; replay and numerical diagnostics |
| Heat diagnostics | Weighted thermal area and count diagnostics, derived from the former FarGradF concept; not a separate detector |
| Radar | TI 3D People Tracking demo, TLV decoding, logging, tracked positions/velocities |
| Fusion | Existing thermal–radar association prototype; uses the **legacy** thermal launcher, not yet the current dual-tracker/heat pipeline |
| RGB training tool | ESP32-CAM + Lepton paired acquisition, mount alignment, calibrated annotation transfer; RGB annotator still experimental |
| Public / desktop interfaces | Hosted browser workspace, independent local web server and native Python GUI; self-contained Windows release |
| Fly gate | Isolated visual-connectome-derived experimental review gate and human-labeling reviewer; no field-trained policy or production integration yet |
| Advanced interpretation | BDH temporal research and V/LLM comparison, not deployed |
| LiDAR / depth | Optional future geometry input; not required or currently implemented |

The old threshold/morphology/component-based classical detector, p-filter, hybrid blob-trigger schedule and related classical experiments are **historical**, not stages of the current thermal launcher. Some legacy files and documentation remain for reproducing earlier research. Kalman tracking is still used. The old FarGradF position gradient has been repurposed for the heat function; it is not used to generate person boxes.

### Hardware and data boundary

| Role | Hardware |
|---|---|
| Thermal | FLIR Lepton 3.1R + PureThermal USB interface; 160 × 120 radiometric frames |
| Radar | TI IWR6843AOPEVM, 60 GHz FMCW |
| RGB (development only) | ESP32-CAM, OV3660, ESP32-CAM-MB serial interface and microSD; nominal 60 mm horizontal baseline from thermal |
| Compute | Raspberry Pi 5 target; macOS and Windows development; Windows/NVIDIA for training and optional CUDA replay |
| Optional future depth | LiDAR or another calibrated depth source, not presently required |

The thermal stream is saved as temperature arrays rather than a conventional identifiable RGB feed. Thermal data may still contain sensitive information; recordings and annotations should be handled accordingly. RGB is **only** for authorized training data acquisition and review, not an input to live occupancy inference. Do not permit fallback to an integrated webcam.

## 2. Quick start

The repository includes source, selected datasets, recordings and weights. For replay without cloning the full repository, use the hosted workspace or standalone Windows release. Source workflows below assume the repository is already available.

### macOS — native Python launcher and simulator

Use the environment described in [Thermal setup](Thermal/README.md). From the repository root, create the environment if necessary:

```sh
cd Thermal
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Install the applicable libuvc and Tk support for your Python/macOS build (see the thermal and camera documentation). An existing working environment can be reused. On an offline replay, neither USB access nor administrator privileges are required.

```sh
# Replay actual stored Celsius frames; no camera needed.
.venv/bin/python integrated_launcher_v2.py \
  --replay logs/capture_20260921_100844 --device cpu --tracker auto

# Open the desktop simulator directly; initially paused.
.venv/bin/python tracking_simulator.py \
  --capture logs/capture_20260918_120141 --device cpu

# Live Lepton only: supply the sensor's VERIFIED TLinear scale.
./run.sh integrated_launcher_v2.py --tracker auto --kelvin-per-count 0.01
```

| Native launcher (replaying thermal data) | Native simulator (replaying 120141) |
|---|---|
| ![Actual native launcher](docs/current/native-launcher.png) | ![Actual native simulator](docs/current/native-simulator.png) |

Use the Launcher and Simulator tabs in the desktop workspace. Select Auto, Precise or Faster K; adjust normal and recovery confidence, contrast, colour mapping and overlays. Play, pause, step, seek and select replay speed (up to 16× requested speed). Actual playback cannot exceed inference throughput. Search circles show recovery regions, not person boxes. Raw detections, tracked boxes and IDs/scores can be toggled independently. Heat settings and history options are available alongside recording controls.

### Browser workspace

**[Public workspace](https://occupancy-thermal-workspace.adeptllama25.chatgpt.site/).** Open Simulator and select a hosted capture. The entire selected recording is downloaded into temporary device memory before replay; switching source, disconnecting or closing the page releases this cache. Recorded temperature data and tracker inference remain local during replay. Import a local capture folder as an alternative. Native USB connection requires the separate Lepton companion for radiometric access; ordinary browser webcam video does not establish calibrated temperatures. No integrated/default webcam should be opened.

![Hosted launcher before connection](docs/current/web-launcher.png)

*Actual launcher UI; no sensor connected. The browser simultaneously supports the simulator shown at the top of this document.*

Available hosted captures:

| Capture suffix | Frames |
|---|---:|
| 100844 | 430 |
| 143233 | 292 |
| 120141 | 521 |
| 150401 | 978 |
| 132447 | 383 |
| **Total** | **2,604** |

The independent **local Python web workspace** in this repository uses the native shared algorithms, not the hosted browser runtime:

```sh
cd Thermal
.venv/bin/python web_workspace.py --no-browser
# Open http://127.0.0.1:8780/
```

![Local Python web simulator running an offline recording](docs/current/local-web-simulator.png)

*Actual local backend, replaying 132447 with Precise K; it uses native Python model/metric implementations.*

For Windows Python installation, use Python 3.12 and [WEB_WORKSPACE.md](Thermal/WEB_WORKSPACE.md); the local server is loopback-only. The native app and server cannot own the same USB camera simultaneously. The local web/native versions are not identical to the latest hosted/standalone renderer; differences are documented below.

### Windows — standalone EXE (preferred for demonstrations)

Download [OccupancyThermalWorkspace v1.2.1](https://github.com/Haneef-Rahman/Occupancy-Detection-Program/releases/tag/thermal-windows-v1.2.1). Run the 64-bit executable directly; no Python, repository clone, separate model or helper installation is required. The executable bundles a fixed WebView2 runtime, model, tracker and UI, extracting its own resources locally. Allow time and free space for first launch. The public edition deliberately contains **no pre-recorded captures**; import a local folder in Simulator instead.

```powershell
cd "$env:USERPROFILE\Downloads"
.\OccupancyThermalWorkspace.exe
```

![Standalone Windows desktop workspace](docs/current/windows-desktop.png)

*Actual public 1.2.1 executable launched on the Windows research PC; screenshot taken without opening a camera.*

For live operation, connect the identified PureThermal/Lepton USB device, refresh USB devices, and select **Connect Lepton**. The updated discovery checks device name and documented PureThermal USB ID; it does not open generic/default cameras. Ensure the sensor outputs TLinear 0.01 K/count for this build. If not detected, check USB connection, camera permissions and device identity rather than choosing another webcam. The release was tested on the project Windows PC, including five live Y16 samples, replay, timeline, settings, recording/export and release of the native camera; the professor's PC was not independently tested. The app is an unsigned research executable.

See [release instructions](Thermal/windows_support/OccupancyThermalWorkspace-README.txt), [verification report](Thermal/windows_support/OccupancyThermalWorkspace-VERIFICATION.json), [checksums](Thermal/windows_support/OccupancyThermalWorkspace-SHA256SUMS.txt) and [Windows Python support](Thermal/windows_support/README.md).

## 3. Thermal perception and tracking

### Per-frame processing

1. Timestamp and decode the identified Lepton's radiometric stream. Confirm fixed TLinear scale; convert raw counts to Celsius, removing telemetry rows where applicable. Host receipt/DMA timing is not exact exposure timing.
2. Convert thermal frame to the detector's expected intensity representation and run the trained YOLO26n model. The single target, **omega (head and shoulders)**, is stored as class 1 in the legacy capture format.
3. Associate normal-confidence detections with Kalman tracks. Preserve measured boxes and explicit uncertainty; handle missed detections under the active tracking policy.
4. Maintain current observed/estimated occupancy and optional Faster K heat diagnostics. Record or export native thermal frames, model boxes and metrics.
5. Planned: an experimental fly gate can request a second look from an advanced reasoning stage. It is not connected to the production detector.

Model selection is handled by [model_registry.py](Thermal/model_registry.py); v5 is the current installed generation. The model's output is a bounded detector proposal and score, not a semantic description or verified count.

| Policy | Behaviour |
|---|---|
| Precise K | Preserves the legacy sparse-scene Kalman/occlusion continuity logic and estimate; may retain unresolved identities |
| Faster K | Conservative image-space motion, size, association and confidence gates; no invented/predicted person boxes. Unresolved identities stay separate from observed counts |
| Auto | Routes using normal-confidence detections and explicit state handover; return to Precise only after a stable sparse interval and no unresolved crowd tracks |

Native defaults: Faster K at more than four separated detections **or** touching boxes; search horizon 2 s from the last normal detection, maximum 14 native px radius, 30 px/s image-speed gate and six recovery regions. Recovery accepts weak evidence only inside the search region and cannot create a new identity. The native implementation uses bounded crop recovery. The hosted/standalone generation instead enters Faster K at seven or more detections sustained for one second, not merely overlapping boxes; it reuses low-confidence full-frame proposals inside the gated circles to avoid repeated YOLO crop passes. These are engineering settings, not physically calibrated velocity limits.

### Occupancy and heat diagnostics

Let O be current observed tracks, E the tracker estimate, R the raw YOLO detections without a tracking ID, and T(x,y) the radiometric temperature in Celsius. In the hosted/standalone generation, the former FarGradF idea is used as an image-row weighting for the diagnostic, so smaller distant heat regions contribute relatively more than near regions:

```text
w(y) = 1 + 2(1 − y/(H−1))               (default linear top-to-bottom gradient)
rFh  = Σ w(y) · 1[28 ≤ T(x,y) ≤ 37] / 400
D    = R + max(O, E)                    (Detected; available in either policy)
Fh   = floor(0.2 · min(rFh, D) + 0.8 · D)
pD   = detection-supported peak with damped changes in rFh
```

For pD, the previous count is adjusted by whole units of 0.2 times the change from its retained heat reference, then bounded below by max(Fh, D) and above by the maximum Detected in the preceding five-second support window (never below the current floor). The reference is reanchored on a bound intervention. Gain, area, temperature band, near/far weighting, exponent and blend coefficients are configurable. Fh and pD activate only after sustained Faster K (default 5 s, at most one entry into Precise K in the last 30 s); they reset outside this gate. The diagnostics never feed back into YOLO or generate boxes. An entire scene warming into the band can produce a very large rFh; neither heat area nor the camera-row gradient proves the presence of a person or measures distance.

**Implementation version note:** root-repository native Python [heat_function.py](Thermal/heat_function.py) and the local Python web server retain an earlier experimental definition: a=0.3, b=0.7, blend baseline = all base detections + max(O,E), Fh = floor(a·rFh + b·baseline), displayed Detected = Fh + R, and pD uses whole changes in rFh with Detected as floor. Native confidence defaults are .374/.18; hosted defaults .25/.05. Do not compare results from the two implementations as if their metric definitions were identical. Heat settings can be changed in the UI.

### Measured replay speed improvement

On the project's Apple M4 CPU/ONNX Runtime Web WASM + Pyodide benchmark (32 consecutive frames each from 100844, 143233 and 150401; 96 total, two warm-up calls excluded), reusing full-frame weak proposals instead of separate crop inference reduced average Faster K processing from **1,050.9 ms to 250.0 ms** (4.20×). Precise K measured 247.1 ms in the same comparison. Extra crop inferences fell from 313 to zero; tracker time alone fell from 8.76 to 4.49 ms. This is one recorded workload, not Raspberry Pi latency, worst-case latency or an accuracy improvement. Faster K is not guaranteed to be faster on every scene or backend.

Reproduce using a saved capture with the same checkpoint, confidence and policy; export per-frame detector, recovery and tracking time separately. Native shared tracking tests:

```sh
cd Thermal
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tracking_simulator.py --headless \
  --capture logs/capture_20260921_100844 --tracker faster --device cpu
```

See the [original replay timing summary](docs/current/summary.json) and [observed-count comparison](docs/current/comparison.json) and [per-frame measurements](docs/current/faster-k-rows.json). See [crowd tracking design](Thermal/CROWD_TRACKING.md) and [simulator instructions](Thermal/TRACKING_SIMULATOR.md) for capture format, timestamp validation, search rules and handover details.

## 4. Development data pipeline and model training

### Thermal recording and annotation

Record temperatures and normal-model proposals (not predicted tracking boxes) with the native launcher R/S buttons or the original thermal recorder:

```sh
cd Thermal
./run.sh dataset_recording.py
.venv/bin/python dataset_pipeline.py --live
```

At the capture-selection stage, choose the stored capture(s) to review; the pipeline creates a merged working directory. To resume, use `--from 3 --root <working-directory>` or the appropriate later stage. The capture format is `npy/` (native 160×120 Celsius), `png/` (fixed temperature-span images), `labels/` (normalized YOLO class-1 omega boxes), `manifest.csv` (recorded timestamps and filenames) and metadata. The seven stages are capture selection, merge, triage of redundant frames, assisted/manual labeling, verification of propagated boxes, worst-first human review, and pruning/dataset build; `--from` resumes a specified stage. For predictions and alignment tools:

```sh
.venv/bin/python predict_gui.py path/to/frame.npy --weights models/v5/best.pt
.venv/bin/python align_gui.py path/to/rgb.jpg path/to/thermal.npy
```

| Prediction inspector | Assisted annotation |
|---|---|
| ![Actual omega prediction inspector](docs/current/predict-gui.png) | ![Actual assisted annotation editor](docs/current/annotate-live.png) |

![Actual worst-first dataset review interface](docs/current/dataset-review.png)

*All three screenshots use stored thermal frames. The prediction inspector’s monocular range is provisional, not a calibrated measurement.*

See [thermal workflow documentation](Thermal/README.md) for detailed controls, and use `--help` for the current CLI. When reading results, distinguish unreviewed proposal labels from human-approved labels. Do not treat failed/empty automatic annotations as negative training data.

### Faster paired RGB/IR acquisition (development only)

The ESP-CAM records JPEGs on microSD via serial commands from the Mac while Lepton streams temperatures to the Mac. RGB images are later downloaded and verified by CRC; timestamps and calibration snapshots identify pairs. This avoids transfer overhead during acquisition but does not establish exposure synchronization.

```sh
# First verify mount calibration, USB serial port, ESP firmware and TLinear scale.
cd Thermal
sudo .venv/bin/python Faster_dataset_recording.py \
  --port /dev/cu.usbserial-DEVICE --count 100 --interval 1 \
  --kelvin-per-count 0.01 --alignment calibration/mounted-20261021.json
# With a configured Windows worker and approved remote machine:
.venv/bin/python windows_pipeline.py annotate paired_recordings/capture_YYYYMMDD_HHMMSS \
  --morph calibration/morph-20261023.json --experimental-annotator
# After reviewing returned labels (never train on unchecked RGB proposals):
.venv/bin/python dataset_pipeline.py --from 3 --root logs/capture_YYYYMMDD_HHMMSS --live --capture-seeds
# Assemble a human-reviewed dataset, holding out whole capture sessions:
.venv/bin/python build_reviewed.py logs/TRAIN_CAPTURE logs/VAL_CAPTURE \
  --val logs/VAL_CAPTURE --out datasets/REVIEWED_DATASET
# Optional remote training (build_reviewed must have written review_audit.json):
.venv/bin/python windows_pipeline.py train datasets/REVIEWED_DATASET --version 6
```

The Windows worker and SSH configuration are machine-specific; establish authorized access, install the Python/CUDA environment, configure the local SSH alias and remote worker paths in `windows_pipeline.py`; `remote_job.py` handles verified archive exchange, and keep credentials outside version control. The ESP-CAM capture firmware must implement STATUS, CAPTURE and GET with the recorder's protocol; these instructions are not a firmware image. `--resume` can resume confirmed pairs. Inspect `--help` for current options.

![Actual thermal and RGB alignment tool](docs/current/align-gui.png)

*Opened using an earlier development-only saved pair to demonstrate the alignment controls. The pictured work-in-progress settings are not the accepted post-mount calibration.*

The mount preset aligns/crops RGB into thermal coordinates. A measured **thin-plate RBF displacement field** then translates each proposed annotation by the vector at its centre before sensor-boundary clipping. It never warps thermal pixels, temperature values or original recordings. The calibration has **69 fit landmarks and 67.48% landmark-hull support**. The remainder is extrapolated and flagged, not measured. The saved field stores coefficients and input hashes; its alignment must match the capture. Depth-dependent parallax remains an approximation.

| Measured support | Full-frame extrapolation |
|---|---|
| ![Measured morph vectors](docs/current/morph-supported.png) | ![Extrapolated morph vectors](docs/current/morph-extrapolated.png) |

See [MORPH_CORRECTION.md](Thermal/MORPH_CORRECTION.md) for provenance, tests and correction details.

**Recorded trial (21–23 October 2026):** 100 thermal/RGB pairs were acquired and RGB transfers CRC-verified; exposure synchronization was not verified. The initial Windows YOLOE-26x `human head and shoulders` prompt trial (confidence .25, imgsz 1280) returned zero proposals across all 100 images. Annotation/exchange wall time was 44.606 s (worker 18.888 s). This validates parts of the transport and processing, **not** annotation accuracy. No nonempty real-world box exercised morph transfer in that trial; deterministic fixture tests did. The >400 reviewed-frame goal and v6 retraining are not complete. Review the transferred boxes manually before using new data.

### YOLO26n v5 — reproducible training data and results

The v5 dataset extends earlier sparse/crowded recordings with manually certified difficult equipment negatives. A person in front of an equipment source remains a person target. Avoid counting unreviewed empty frames as negatives.

| Split | Images | Omega boxes | Empty reviewed frames |
|---|---:|---:|---:|
| Train | 4,647 | 19,914 | 332 |
| Validation | 1,162 | 4,864 | 81 |
| Total | **5,809** | **24,778** | **413** |

Dataset: [v5.zip](Thermal/datasets/v5.zip). Checkpoint: [best.pt](Thermal/models/v5/best.pt). Training: [train_v5.py](Thermal/train_v5.py). Ultralytics YOLO26n, pretrained initialization, 150 epochs, imgsz 640, batch 32, six workers, CUDA device 0; RAM cache disabled to avoid the measured resize/cache pressure encountered in the v4 attempt. Ultralytics 8.4.125 is pinned by the training script; the archived checkpoint hash matches the repository v5 checkpoint (SHA-256 `6cfc98ccf80de43f99e76fb96d5bd64331ce65422261c1e4442ae905280fd152`). The recorded training run lasted 4,096.68 s (68.28 min). These are validation-set detection metrics, not independent field occupancy/tracking accuracy.

| Epoch | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|
| 145 (highest logged mAP50–95) | .98625 | .98006 | .99331 | .89247 |
| 150 (final logged epoch) | .98869 | .97697 | .99345 | .89093 |

![Actual v5 training history](docs/current/v5/results.png)

[Full logged epoch CSV](docs/current/v5/results.csv) · [Precision–recall curve](docs/current/v5/BoxPR_curve.png) · [F1 curve](docs/current/v5/BoxF1_curve.png) · [Confusion matrix](docs/current/v5/confusion_matrix.png). [Training arguments](docs/current/v5/args.yaml) (machine-specific paths generalized). These plots were produced by the original training run, not generated for the README.

Reproduce on a Windows machine with CUDA and compatible Python/PyTorch/Ultralytics versions. Use the [official PyTorch selector](https://pytorch.org/get-started/locally/) for the GPU environment, extract the v5 dataset, edit the script's DATA path to the actual dataset YAML, and run from the environment with the training data available:

```powershell
python train_v5.py
```

Keep the exact split and configuration when comparing results; report precision, recall, mAP50 and mAP50–95 with the model and dataset hashes. Archive the run CSV, plots and best checkpoint. Evaluate later on whole unseen recording sessions, especially dense occupancy, static equipment, occlusion and temperature drift: the detector's validation score does not establish person-count accuracy on these cases. See [Ultralytics documentation](https://docs.ultralytics.com/) for training interfaces.

## 5. Radar and fusion

The existing mmWave branch uses TI IWR6843AOPEVM running TI's 3D People Tracking demo. Its embedded tracker supplies decoded position and motion measurements rather than requiring host-side raw radar DSP. See [mmWave/README.md](mmWave/README.md) for firmware/configuration, parser, serial-port setup, raw and logged replay examples and earlier demonstrations. The radar firmware constraint and calibration procedure remain relevant to that legacy branch. Prior demonstrations logged approximately 16.7 radar frames/s (2,003 frames in the documented run) and single-subject vital signs; these are historical observations, not new validated accuracy claims.

```sh
cd mmWave
.venv/bin/python ti_track.py --self-test
.venv/bin/python ti_track.py --cfg configs/AOP_9m_default.cfg --seconds 30
.venv/bin/python adaptive.py --replay logs/session.jsonl
```

The first command is hardware-free; the second needs radar; select an actual saved JSONL session for the third. The TI visualizer requires the TI Radar Toolbox and an appropriate configuration. [Stored TI visualizer screenshot (earlier vital-signs demonstration)](mmWave/figures/ti_visualizer_vital_signs.png). No new radar hardware capture was made for this update.

[Fusion/fuse.py](Fusion/fuse.py) projects radar positions into thermal coordinates and associates detections, retaining the thermal tracking identity and using radar motion. See [Fusion/README.md](Fusion/README.md). **This is an earlier fusion prototype**; current Precise/Faster K switching, heat diagnostics, Fly Gate and BDH are not integrated into it.

```sh
cd Fusion
sudo ../Thermal/.venv/bin/python fuse.py --live --adaptive
```

This hardware command needs calibrated sensors, the correct serial configuration and compatible legacy dependencies. Only run on the identified project sensors. Use the corresponding stored logs and the documented replay commands for sensor-free reproduction.

## 6. Experimental fly gate and advanced reasoning

### Fly Gate Baseline (December 2026)

The intended path is current thermal detector/tracker → fly-derived review gate → more expensive visual/temporal interpretation **only when needed**. The gate issues a 0–1 diagnostic score and keep/review decision; it is not a detector, motor controller, whole-brain simulation, or current deployed reasoning system.

The baseline uses an anatomically selected visual pathway from FlyWire FAFB v783: Dm2, Sm16, Mi15, Mi4 → MeTu1 → TuBu08 → ER4d, both hemispheres. This subset has **1,422 neurons, 4,397 directed connections and 50,499 counted synapses**. It uses fixed normalized log-synapse weights and engineering input placement, with a 4×6 spatial grid × four thermal-derived channels (peak mass, confirmed tracks, weak tracks, motion). A running trace and trainable decision policy implement the synthetic contextual-bandit baseline. It is not a validated biological simulation. The graph excludes motor and unrelated sensory pathways.

The synthetic reward is −e for continue and −0.35−0.20e for review, with simulated count error e capped at three. This is an assumed review benefit/cost, not a measured VLM or BDH improvement.

| Held-out synthetic metric | Nominal | Shifted |
|---|---:|---:|
| Fly gate mean reward | −0.4123 | −0.5234 |
| Raw-grid policy mean reward | −0.4120 | −0.5224 |
| Always review mean reward | −0.4696 | −0.5109 |
| Never review mean reward | −0.5979 | −0.8045 |
| Fly gate review rate | 55.4% | 75.5% |

Training used 480 synthetic episodes; validation 100; nominal/shifted holdouts 120 each (84 simulated decisions per episode). Paired bootstrap intervals for fly versus raw-grid span zero: **no demonstrated connectome advantage**. A prepared-packet gate-only update measured 0.0166 ms p95 on the Windows research PC; this excludes detection, tracking, capture and higher inference.

The [Windows Fly Gate Baseline reviewer](Thermal/windows_support/fly-gate-baseline/README.md) packs recordings into memory-mapped arrays, provides frame/interval review and equipment annotations, and optionally overlays cached CUDA detector/tracker replay plus simulated neural activity history and selected neurite skeletons with adjustable sections. The CUDA replay runs YOLO on GPU; tracking remains on CPU. The recorded RTX 5060 Ti test processed 3,887 frames in 21.28 s with peak CUDA allocation of 380.67 MiB (batched offline replay, not real-time end-to-end latency; [run data](docs/current/fly-replay.json)). [Synthetic training data and evaluation](docs/current/fly-training.json).

![Native thermal training reviewer](docs/current/fly-reviewer.png)

![Actual reviewer with FlyWire anatomy and activity diagnostics enabled](docs/current/fly-brain-ui.png)

*Published reviewer opened on capture 152054 with the previously computed CUDA replay and selected anatomical reconstruction. The score is the synthetic v0 policy's uncalibrated output, not the user's supervision.*

*Actual review application opened on a stored capture, before supervision.*

![Stored visual pathway and activity preview](docs/current/fly-anatomy-preview.png)

*Existing research figure: selected FlyWire-reconstructed neurites, a cross-section and simulated activity history. This is not a CT scan of live activity or a screenshot of a calibrated biological model.*

 The selected review order is **152054 → 141503 → 132447 → 120141 → 150401 → 115311** (equipment negatives). A fixed hot screen in 120141 should be labeled as equipment separately from people. Human supervision must establish independent visible counts and boxes, uncertain spans and equipment regions before policy training. A model's own outputs cannot substitute for ground truth.

From the repository root, use the reproducible setup, anatomy fetch, pack, review, CUDA replay and synthetic policy commands in the [reviewer guide](Thermal/windows_support/fly-gate-baseline/README.md). Real-data gate training remains a later experiment. References: [Dorkenwald et al., Nature 2024](https://doi.org/10.1038/s41586-024-07558-y), [Matsliah et al., Nature 2024](https://doi.org/10.1038/s41586-024-07981-1), [Garner et al., Nature 2024](https://doi.org/10.1038/s41586-024-07967-z); [FlyWire attribution and data terms](https://join.flywire.ai/guidelines). The downloaded connectome has separate terms from repository source code.

### BDH and V/LLM pathways — research architecture

A bounded temporal scene state, rapid local updates and asynchronous interpretation are research goals. The experimental BDH-inspired temporal model is not a substitute claim for a general-purpose vision-language model. It has been explored separately using synthetic temporal occupancy tasks. The 4 November 2026 frozen-checkpoint evaluation reused three trained instances, 5,120 unique synthetic frames per condition:

| Scene count MAE (lower is better) | Standard | Shifted |
|---|---:|---:|
| BDH-inspired model | .106 | .177 |
| GRU baseline | .119 | .141 |

Paired episode bootstrap intervals include zero in both conditions. The Apple M4 CPU-only compact update p95 was 0.997–1.132 ms for the BDH candidate; that excludes deployed sensors, detection, and unrestricted visual reasoning. 63 software tests passed with an 80-frame replay-equivalence verification. [Archived synthetic evaluation](docs/current/bdh-synthetic-summary.json). This is a separate research-workspace experiment, not an executable shipped by the main repository. The recurrence reference is [The Dragon Hatchling (academic preprint)](https://arxiv.org/abs/2509.26507) and [pinned official Pathway implementation](https://github.com/pathwaycom/bdh/blob/2b0d7a45b058d4309c84a10e0768d541fe18bdc2/bdh.py); the prototype adapts it to structured temporal occupancy observations. No end-to-end millisecond latency, equivalent reasoning quality or deployment budget is established. LiDAR is optional; RGB capture remains limited to dataset development.

<details>
<summary>Existing BDH reasoning architecture diagram</summary>

![Stored BDH research reasoning pipeline](docs/current/bdh-reasoning.png)

*Research planning diagram, not an implementation or measured performance guarantee.*
</details>

<details>
<summary>Existing parallel V/LLM architecture diagram</summary>

![Stored V/LLM alternative master diagram](docs/current/vlm-master.png)

*Alternative research path: conventional continuous tracking, with bounded asynchronous image/scene requests to a local or hosted VLM and freshness/evidence checks before accepting a revision. Neither inference backend is deployed here. External API latency and local memory/compute requirements depend on workload and model.*
</details>

## 7. Repository guide and reproducibility

| Location | Purpose |
|---|---|
| [Thermal/](Thermal/) | Acquisition, detector, tracker, UI, annotations, model training and replay |
| [Thermal/models/](Thermal/models/) | Versioned thermal models v1–v5 |
| [Thermal/datasets/](Thermal/datasets/) | Training datasets; keep recorded capture provenance and review state |
| [Thermal/logs/](Thermal/logs/) | Recorded thermal captures, session metrics and historical research logs |
| [Thermal/calibration/](Thermal/calibration/) | Development RGB alignment and morph calibration |
| [Thermal/windows_support/](Thermal/windows_support/) | Windows adapters, setup, standalone release instructions and Fly Gate reviewer |
| [mmWave/](mmWave/) | Radar hardware, configuration, TLV decoding and logging |
| [Fusion/](Fusion/) | Legacy radar/thermal association prototype |
| [docs/current/](docs/current/) | Current UI screenshots, archived research figures and recorded training evidence |

For meaningful comparisons, preserve capture ID, recorded timestamps, verified TLinear scale, selected model hash, policy and all confidence/heat parameters. Report per-stage execution times and hardware, counted frames, observed/estimated results, and limitations. Keep human-reviewed truth distinct from predictions and synthetic evaluations. Do not assume replay speed is hardware sampling rate or that a resource estimate proves equivalent reasoning quality.

See [documentation evidence and change trace](docs/current/README.md) for the origin of every screenshot, figure and data file. This overview reflects the 92 subsequent repository commits after [78b0887 (1 September 2026)](https://github.com/Haneef-Rahman/Occupancy-Detection-Program/commit/78b088734) through [35c1c87 (10 December 2026)](https://github.com/Haneef-Rahman/Occupancy-Detection-Program/commit/35c1c87b3). Some subdirectory documents deliberately describe older versions and historical results; prefer the exact code and version-specific documentation when reproducing a run.

## License

Source code is distributed under the repository's [MIT license](LICENSE). Third-party model/software and externally downloaded datasets have their own license terms; consult the respective notices, including the Windows release notices and FlyWire data citation guidelines. Do not publish private RGB captures, user-specific SSH configuration, credentials or unpublished human review labels.
