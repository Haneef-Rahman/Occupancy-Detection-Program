# Documentation evidence

Collected for the main README revision of 12 December 2026. Repository baseline: `78b088734` (1 September); audited through `35c1c87b3` (10 December), 92 subsequent commits. The update changes documentation only. Application screenshots show actual interfaces using existing recordings; no screen recording or AI image generation was used.

## Change trace

| Change | Representative commits / implementation |
|---|---|
| Thermal acquisition, annotation, review and v3–v5 dataset generation | `b1c8ab04a`, `be594f273`, `f60683f5a`, `25129a163`, `c464be903`, `d8b6d8c08`, `0a1008eaf` |
| Windows adapters and validation | `120204a2e`, `e11e0f2b5`, `a6b48bb6f`; `Thermal/windows_support/` |
| RGB alignment, predictor, paired acquisition and remote worker | `847d01d71`, `bdb128db2`, `1d652c5ab`, `b39bb95d3`, `a395c2ab7`, `5552befca`, `5ac36979a` |
| Precise/Faster K, simulator, dashboard and heat metrics | `b3c2a43e0`, `faa069fa8`, `3b35ffba7`, `946a7c565`, `5759f89c7`, `4040b5a96`, `a1d943d3b`, `422cd9d98` |
| Cumulative morph field and integration | `ed512d2da`, `563d82cdd`, `10e5b2dab` |
| Local web workspace, standalone Windows release and USB discovery | `94982346a`, `6bf88a262`, `c8d8a335d` |
| Fly Gate Baseline | `35c1c87b3` |

The hosted renderer and Windows release bundle include a later heat/tracker revision than the native Python modules. The root README documents the difference and does not claim a single identical algorithm across all entry points.

## Screenshot and figure provenance

| File | Original source / reproduction |
|---|---|
| `native-launcher.png` | `integrated_launcher_v2.py`, replay of capture 100844, forced Faster K on CPU. |
| `native-simulator.png` | Native `tracking_simulator.py` / `launcher_desktop.py` interface, actual replay of 120141 using Auto routing. Native heat values are old-definition diagnostic values. |
| `web-simulator.gif` | Loop of 52 consecutive offline UI renderings (frames 67–118 of capture 100844, 120 ms each); no camera or desktop screen recording. |
| `web-launcher.png`, `web-simulator.png` | Actual browser renderer from the saved public deployment distribution, opened locally; Launcher disconnected, Simulator playing 100844. |
| `local-web-simulator.png` | `web_workspace.py`, temporary source root, replay of 132447. |
| `windows-desktop.png` | Actual 1.2.1 public Windows executable, started on the Windows research PC and photographed at the application-window level, without opening a camera. |
| `predict-gui.png` | `predict_gui.py`, 132447 frame 100, v5. |
| `annotate-live.png` | `annotate_live.py`, scratch copy of thermal capture 132447 frames 100–102 with capture seeds; no annotation changes made. |
| `dataset-review.png` | `review.py --frames`, scratch subset of the existing human-labelled merged capture (23 September 2026); no approvals/deletions performed. |
| `align-gui.png` | `align_gui.py`, historical 19 October development RGB–IR pair; not the final calibration. |
| `fly-reviewer.png` | Published Fly Gate Baseline Python reviewer, opened on packed 152054, no labels written. |
| `fly-brain-ui.png` | Actual published reviewer with previously computed CUDA replay for 152054 plus downloaded selected-neuron skeletons. No user labels written. |
| `fly-anatomy-preview.png` | Existing 10 December research visualisation of thermal-peak projected activity, actual FlyWire skeleton geometry and Y section. Not a live biological measurement. |
| `morph-supported.png`, `morph-extrapolated.png` | Original 23 October cumulative calibration fit plots from the accepted 69-point field. Cyan indicates fit-hull support, orange extrapolation. |
| `bdh-reasoning.png`, `vlm-master.png` | Previously saved BDH and alternative V/LLM research architecture diagrams. Not production diagrams or quantitative benchmarks. |
| `v5/*.png` | Original Ultralytics training output plots recovered from the Windows v5 run. |

Radar/vital-sign screenshot is already archived under `mmWave/figures`; no new hardware-only acquisition was performed. The capture controls in the launcher and simulator are represented in the workspace screenshots.

## Data provenance and reading

- **v5:** `v5/results.csv` is the original 150-epoch run log. `v5/args.yaml` preserves the run configuration with machine-specific paths generalized. The archived `best.pt` SHA-256 was verified against the repository model: `6cfc98ccf80de43f99e76fb96d5bd64331ce65422261c1e4442ae905280fd152`. The v5 dataset ZIP was independently counted: 4,647 train images/19,914 boxes/332 empty labels; 1,162 validation images/4,864 boxes/81 empty labels. Dataset ZIP SHA-256: `fbb5975191649945dd4757ee9bbdfea5f54111615e822b134fbf300fbfdbd53e`. CSV metrics are per-epoch validation measures, not independently evaluated count or tracking performance.
- **Faster K:** `summary.json`, `comparison.json` and `faster-k-rows.json` are archived from the 23 October speed-up experiment. It used the first 32 consecutive frames from each of 100844, 143233 and 150401, one full-frame forward pass shared between the modes, two warm-up calls excluded, actual ONNX Runtime Web one-thread CPU/WASM and Pyodide on Apple M4. Compute excludes UI rendering, cache/network and replay wait. The row data support per-stage and per-capture comparisons; no independent count accuracy was measured. The old crop-based and new full-frame weak-proposal methods can produce different observations.
- **Fly gate:** `fly-training.json` is the original synthetic policy evaluation; `fly-replay.json` records actual GPU-assisted offline replay. Gate training rewards assume a simulated second-look benefit. The cached replay has no independent annotation labels and is not a reward outcome study.
- **BDH:** `bdh-synthetic-summary.json` is the saved 4 November fresh synthetic holdout evaluation. It uses frozen learned checkpoints and shared inputs, not a real-sensor system comparison. Scene MAE excludes unknown counts; read alongside coverage and paired episode-bootstrap intervals. The separate prototype is not packaged in this repository.

Do not equate detection mAP, count error, review rate, synthetic reward or model-only latency: each answers a different question. The main README links commands, underlying source, datasets, and available release verification records.
