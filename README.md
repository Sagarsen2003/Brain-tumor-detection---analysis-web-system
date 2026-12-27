<div align="center">

# <img src="static/favicon.svg" width="32" height="32" alt="NeuroLens icon"> NeuroLens — Brain Tumor Detection & Analysis Web System

**CPU-Only Multi-Task MRI Classification & Tumor Segmentation Web App Comparing CNN and DCN Models**

Built with **Python 3.13**, **Flask**, **Waitress**, **ONNX Runtime**, **PyTorch**, **NumPy**, and **Pillow** — compares a shallow Convolutional Neural Network (**CNN**) and a Deep Convolutional Network (**DCN**) side-by-side on single T1 brain MRI slices, producing four-class probability scores, independent amber segmentation overlays, cosine-similarity training references, and screened benchmark analytics locally (`127.0.0.1`) or hosted on **Vercel** with zero external API keys or scan persistence.

![Python](https://img.shields.io/badge/Python-3.13-FF9900?style=for-the-badge&logo=python&logoColor=white)
![Web Framework](https://img.shields.io/badge/Web%20App-Flask%20%2B%20Waitress-00A8E8?style=for-the-badge&logo=flask&logoColor=white)
![Inference](https://img.shields.io/badge/Inference-ONNX%20Runtime%20CPU-3B82F6?style=for-the-badge&logo=onnx&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-BRISC%202025-00B37E?style=for-the-badge)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://neurolens-brain-tumor-detection.vercel.app)

**Live App:** [neurolens-brain-tumor-detection.vercel.app](https://neurolens-brain-tumor-detection.vercel.app) · Developed by [Sagar Sengupta](https://github.com/Sagarsen2003)

</div>

> [!WARNING]
> **Educational & Academic Use Only:** These models have **no clinical validation** and must never be used for diagnosis, screening, treatment, or medical reassurance. Use de-identified T1 MRI slices only.

---

## 📸 Live Web App Demos

*Captured directly from the live `app.py` → `ONNX Runtime` → NeuroLens Web UI pipeline — [open live Vercel deployment](https://neurolens-brain-tumor-detection.vercel.app) or run locally on CPU (`127.0.0.1:5050`).*

| DCN Analysis: Glioma (`85.9%` · Overlay) | CNN Disagreement: Meningioma (`55.6%`) | Model Comparison Dashboard (`Screened`) |
| :---: | :---: | :---: |
| ![DCN Glioma Analysis Demo](docs/images/demo_dcn_analysis.png) | ![CNN Disagreement Demo](docs/images/demo_cnn_analysis.png) | ![Model Comparison Dashboard Demo](docs/images/demo_model_comparison.png) |

<div align="center">

### 🎬 End-to-End Working Demo Walkthrough

*Selecting a BRISC sample → Running dual-model CPU inference → Inspecting original vs. amber overlay → Comparing DCN vs. CNN → Viewing nearest training reference → Exploring screened benchmark curves.*

![NeuroLens Live Working Demo Walkthrough](docs/images/demo_walkthrough.gif)

</div>

---

## 📁 Project Structure

- [app.py](app.py) — Flask + Waitress web server (loopback-only `127.0.0.1` locally and top-level WSGI `app` entrypoint on Vercel) handling in-memory image decoding, `/analyze` dual-model CPU inference, CSP/`no-store` security headers, duplicate-listener detection, and CLI launch options (`--open`, `--port`)
- [vercel.json](vercel.json) & [.python-version](.python-version) — Vercel Python `3.13` runtime pin and Flask function configuration (`maxDuration: 60`, excluding training/test/docs artifacts from the serverless bundle)
- [imaging.py](imaging.py) — Shared `128 × 128` MRI preprocessing pipeline enforcing `8 MB` / `12 MP` / `64 px` limits, single-frame JPG/PNG decoding, EXIF orientation transpose + metadata stripping, and `[-1, 1]` float32 normalization
- [predict.py](predict.py) — CPU-only `onnxruntime.InferenceSession` loader (`CPUExecutionProvider`, 3 intra-op threads) computing softmax class scores, `0.5` sigmoid (`mask >= 0`) binary masks, and L2-normalized feature embeddings
- [networks.py](networks.py) — Multi-task PyTorch `ScanNet` architecture defining shallow **CNN** and deep **DCN** encoder-decoder networks along with the composite cross-entropy + soft Dice + BCE objective
- [prepare.py](prepare.py) — Safe in-archive BRISC 2025 dataset builder (`data/brisc.zip` → `data/train.npz` & `data/test.npz`) deduplicating exact grayscale arrays across splits without extracting untrusted paths
- [train.py](train.py) — Mixed-augmentation PyTorch trainer (`AdamW` + `OneCycleLR`, checkpoint resume with `--model` / `--resume`) exporting `models/CNN.onnx` and `models/DCN.onnx` at opset 17
- [split_audit.py](split_audit.py) — Pre-evaluation leak detector computing original and horizontally mirrored `128 × 128` Pearson correlation (`≥ 0.99`) to flag training matches, test repeats, and label conflicts
- [evaluate.py](evaluate.py) — Screened ONNX evaluation runner generating [models/metrics.json](models/metrics.json), the 256-image cosine-similarity gallery ([models/gallery.npz](models/gallery.npz)), and median-area axial test samples
- [verify.py](verify.py) — Live end-to-end HTTP auditor sending all BRISC test JPEGs to `/analyze`, verifying exact ONNX parity, overlay alignment, mask area/centroid, gallery references, and exporting `reports/cases.csv`
- [test_system.py](test_system.py) — `unittest` suite covering split screening, metric formulas, non-square JPEG decoding, Flask route security/headers, upload validation, and ONNX-to-metrics consistency
- [backup.py](backup.py) — Creates and verifies a self-contained portable backup ZIP (`Brain_Tumor_Detection_System.zip`) excluding environments, caches, and full training archives
- [Start.bat](Start.bat) — One-click Windows launcher that bootstraps a Python 3.13 `.venv` via `uv` if needed and opens NeuroLens in your default browser
- [templates/index.html](templates/index.html), [static/app.js](static/app.js), [static/style.css](static/style.css), [static/favicon.svg](static/favicon.svg) — Responsive single-page UI featuring drag-and-drop MRI viewer, model switcher, training curves SVG, confusion matrices, and in-tab `Recent searches`
- [models/](models/) — Ready-to-run exported ONNX weights ([CNN.onnx](models/CNN.onnx), [DCN.onnx](models/DCN.onnx)), training reference gallery ([gallery.npz](models/gallery.npz)), and screened metrics ([metrics.json](models/metrics.json))
- [static/samples/](static/samples/) — Bundled grayscale axial test slices (`0.png`–`3.png`) across all four classes (`Glioma`, `Meningioma`, `Pituitary`, `No tumor`)
- [docs/images/](docs/images/) — Live-captured web UI demo screenshots and animated end-to-end walkthrough GIF
- [requirements.txt](requirements.txt) & [requirements-train.txt](requirements-train.txt) — Minimal inference runtime dependencies and optional PyTorch/ONNX training dependencies

---

## ☁️ Hosted & Local Deployment

### Live Deployment on Vercel

NeuroLens is deployed on Vercel's Python `3.13` runtime using [vercel.json](vercel.json) and [.python-version](.python-version):

- **Production URL:** [https://neurolens-brain-tumor-detection.vercel.app](https://neurolens-brain-tumor-detection.vercel.app)
- **Runtime:** Flask WSGI (`app.py`) + ONNX Runtime CPU (`Fluid Compute`, `maxDuration: 60s`)
- **Upload Note:** Hosted Vercel Functions cap request bodies at `4.5 MB` (vs. `8 MB` when running locally). *(If Vercel Deployment Protection is enabled on `.vercel.app` team defaults, sign into Vercel or adjust Project Settings → Deployment Protection for public access.)*

---

## 🚀 Run on Your Own Machine

### Prerequisites

- **OS:** Windows 10/11 *(for `Start.bat`)* or macOS / Linux *(manual Python setup)*
- **Python:** Python 3.13 *(tested on Python 3.13.17)*
- **Hardware:** Standard CPU only — no GPU, CUDA, API key, or internet access needed at runtime

### 1. One-Click Launch on Windows (`Start.bat`)

Pre-trained ONNX models, reference gallery, and test samples are included in the repository:

1. Clone or download the repository.
2. Double-click **[Start.bat](Start.bat)**.
3. If `.venv` is absent and `uv` is installed, `Start.bat` automatically creates a Python 3.13 virtual environment, installs [requirements.txt](requirements.txt), and launches **`http://127.0.0.1:5050`**.
4. Leave the console window open while using the app; press **`Ctrl+C`** there to stop cleanly.

### 2. Clone & Manual Setup (PowerShell)

```powershell
git clone https://github.com/Sagarsen2003/Brain-tumor-detection---analysis-web-system.git
cd Brain-tumor-detection---analysis-web-system

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py --open
```

*(Using `uv`? Run `uv venv --python 3.13 .venv` followed by `uv pip install --python .venv\Scripts\python.exe -r requirements.txt`.)*

### 3. CLI Flags (`app.py`)

If port `5050` is already occupied, launch on a custom port:

```powershell
.\.venv\Scripts\python.exe app.py --port 5051 --open
```

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--open` | `false` | Automatically opens `http://127.0.0.1:<port>/` in your default web browser. |
| `--port <int>` | `5050` | Binds the Waitress loopback HTTP server (`127.0.0.1`) to a custom port. |

---

## 🖥️ Web App Workflow & Controls

| Feature | How It Works |
| :--- | :--- |
| **Scan Input** | Select one of the 4 bundled axial BRISC samples (`Glioma`, `Meningioma`, `Pituitary`, `No tumor`), drag-and-drop a slice, or click **Upload MRI** (single-frame JPG/PNG, `≥ 64 px` per side, `≤ 8 MB`, `≤ 12 MP`). |
| **Explicit Inference Trigger** | Preview dimensions update immediately on selection; clicking **Analyze** posts the raw image bytes to `/analyze` with `X-MRI-Request: 1` and runs both ONNX models in memory. |
| **DCN ↔ CNN Switcher** | Toggle between **DCN** and **CNN** results. When the models disagree on top class (e.g., the bundled **Glioma** sample), NeuroLens flags **Classes differ**. Independent class vs. empty-mask conflicts show an uncertainty notice. |
| **Original ↔ Overlay Viewer** | Compare the grayscale MRI against the amber predicted mask (`sigmoid ≥ 0.5`), inspect the 3×3 image-grid centroid (**Region on image**) and 2D pixel share (**Image area**), or expand to fullscreen. |
| **Training Reference Modal** | Click **Training reference** to view the closest labeled BRISC 2025 training image in the predicted class by normalized bottleneck cosine similarity (overlay shows ground-truth dataset mask). |
| **Model Comparison (`#comparison`)** | Inspect side-by-side overlays for the active scan, screened aggregate bars, 25-epoch training accuracy/loss SVG curves, per-class metrics, and interactive confusion matrices. |
| **Recent Searches** | Retains up to **5** successfully analyzed user uploads in tab memory (`View results` or `Compare`); excludes samples and clears automatically on page reload or **Clear history**. |

---

## 🧠 Model Architecture & Inference Pipeline

Every scan passes through a shared three-stage CPU pipeline (`imaging.py` → `networks.py` → `predict.py`):

1. **Decoding & Normalization (`imaging.py`)**: Validates size, dimensions, and single-frame format; applies EXIF orientation; converts to 8-bit grayscale (`L`); clears metadata; resizes bilinearly to `128 × 128`; and scales pixels to `[-1.0, 1.0]`.
2. **Multi-Task `ScanNet` Backbone (`networks.py`)**: A 5-stage strided convolutional encoder feeds two independent heads:
   - **Classification Head**: Global average pooling over the bottleneck feature map (`e.mean((2, 3))`) → `Dropout(0.25)` → `Linear(e, 4)` predicting `Glioma`, `Meningioma`, `Pituitary`, and `No tumor`.
   - **Segmentation Head**: 4-stage nearest-neighbor skip-connection decoder (`dec4`–`dec1`) → `1 × 1` convolution + `2×` bilinear upsampling producing a `128 × 128` lesion mask (`mask >= 0`, equivalent to `sigmoid ≥ 0.5`).
3. **ONNX Inference & Reference Retrieval (`predict.py`, `app.py`)**: Both `CNN.onnx` and `DCN.onnx` run via `onnxruntime` (`CPUExecutionProvider`). L2-normalized bottleneck embeddings are matched via dot product against `64` saved training references per class (`256` total) in `models/gallery.npz`.

### Architecture Comparison (`ScanNet`)

| Property | CNN (`ScanNet(deep=False)`) | DCN (`ScanNet(deep=True)`) |
| :--- | :---: | :---: |
| **Convolutions per Block (`depth`)** | `1` (`Conv2d → BatchNorm2d → ReLU`) | `2` (`(Conv2d → BatchNorm2d → ReLU) × 2`) |
| **Stage Channel Widths** | `12 → 24 → 40 → 64 → 96` | `16 → 32 → 64 → 96 → 160` |
| **Exported ONNX Size** | `~934 KB` ([models/CNN.onnx](models/CNN.onnx)) | `~4.05 MB` ([models/DCN.onnx](models/DCN.onnx)) |
| **Training Schedule** | `25` epochs · batch `64` · `AdamW` + `OneCycleLR` | `25` epochs · batch `64` · `AdamW` + `OneCycleLR` *(resumed after epoch 15)* |
| **Composite Objective** | `CrossEntropy(smooth=0.025) + 2·(1 - SoftDice) + 3·BCEWithLogits` | `CrossEntropy(smooth=0.025) + 2·(1 - SoftDice) + 3·BCEWithLogits` |

---

## 📊 Dataset Screening & Benchmark Results

Data originates from **[BRISC 2025 on Kaggle](https://www.kaggle.com/datasets/briscdataset/brisc2025)** by Fateh et al. ([Scientific Data paper](https://doi.org/10.1038/s41597-026-06753-y) · [arXiv preprint](https://arxiv.org/abs/2506.14318)).

### Pre-Evaluation Leak Screening (`split_audit.py`)

Before computing benchmarks, `split_audit.py` compares centered `128 × 128` grayscale test slices against both training slices and other test slices in **original** and **horizontally mirrored** orientations (`Pearson r ≥ 0.99`). This supersedes the earlier unscreened 894-slice figures (`95.41%` / `98.77%`):

| Original Test Slices | Mirrored Training Matches | Direct Training Matches | Test Repeats | Label Conflicts | Screened Test Set Retained |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `894` | `460` excluded | `2` excluded | `35` excluded | `2` excluded | **`395`** *(`176` Glioma · `25` Meningioma · `57` Pituitary · `137` No tumor)* |

*(Note: Screening removes near-identical image arrays; independent patient-level separation is not verified by the dataset metadata.)*

### Screened Model Performance (`395` Test Slices · `258` Tumor-Labeled)

| Model | Correct | Accuracy | Macro Precision | Macro Recall | Macro F1 | Mean Dice | Mean IoU | Empty Mask (`No tumor`) | Missed Tumors | Zero-Overlap Masks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNN** | `369 / 395` | `93.42%` | `85.71%` | `87.73%` | `86.60%` | `63.50%` | `52.72%` | `100.0%` | `9` | `24` |
| **DCN** | **`385 / 395`** | **`97.47%`** | **`94.05%`** | **`94.29%`** | **`94.14%`** | **`67.04%`** | **`56.47%`** | `100.0%` | **`3`** | **`23`** |

### Per-Class Breakdown & Paired Outcomes

| Class | Test Count | CNN Precision / Recall / F1 | DCN Precision / Recall / F1 |
| :--- | :---: | :---: | :---: |
| **Glioma** | `176` | `99.4%` / `90.9%` / `95.0%` | `100.0%` / `97.2%` / `98.6%` |
| **Meningioma** | `25` | `57.7%` / `60.0%` / `58.8%` | `83.3%` / `80.0%` / `81.6%` |
| **Pituitary** | `57` | `91.9%` / `100.0%` / `95.8%` | `95.0%` / `100.0%` / `97.4%` |
| **No tumor** | `137` | `93.8%` / `100.0%` / `96.8%` | `97.9%` / `100.0%` / `98.9%` |

- **Paired Agreement (`395` slices):** Both correct on **`367`** · DCN only correct on **`18`** · CNN only correct on **`2`** · Both wrong on **`8`** (`4` predicting the same incorrect class).
- The four bundled samples in [static/samples/](static/samples/) are median-area axial slices from the screened test set; **Glioma (`0.png`)** specifically showcases a case where **DCN** predicts `Glioma` while **CNN** predicts `Meningioma`.

### Run Automated Tests & Live Audit

```powershell
# Run unit & web endpoint tests
.\.venv\Scripts\python.exe -m unittest -v

# Optional: Audit all 894 BRISC test JPEGs against the running local server (requires data/brisc.zip & prepared .npz files)
.\.venv\Scripts\python.exe verify.py --port 5050
```

`verify.py` validates SHA-256 checksums, live `/analyze` outputs, mask alignment, areas, centroids, cosine references, confusion matrices, and writes per-slice results to `reports/cases.csv` (filter `status == included` to reproduce the `395`-slice comparison).

---

## 🏋️ Training Reproduction & Portable Backup

### Retrain from BRISC 2025 Archive

Place the Kaggle archive at `data/brisc.zip` (keep a backup of `models/` beforehand since retraining overwrites the exported ONNX files and metrics). The original build trained with PyTorch `2.7.1` + CUDA `12.6`; CPU training also works at reduced speed:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv\Scripts\python.exe prepare.py
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe -m unittest -v
```

*(For a `uv`-created `.venv`, replace the first command with `uv pip install --python .venv\Scripts\python.exe -r requirements-train.txt`.)*

- **Resume interrupted training:**
  ```powershell
  .\.venv\Scripts\python.exe train.py --model DCN --resume
  ```
  *(Note: the supplied `DCN` model resumed after epoch 15 from legacy weights with the learning-rate schedule stepped forward and `AdamW` moments restarted.)*

### Portable Backup (`backup.py`)

Create and verify a clean, self-contained `Brain_Tumor_Detection_System.zip` containing source code, tests, ONNX weights, gallery, samples, and demo assets (excluding `.venv/`, `data/`, `uploads/`, and caches):

```powershell
.\.venv\Scripts\python.exe backup.py
```

---

## 🔒 Privacy, Security & Limitations

- **Network & Storage Isolation:** Locally, the server binds strictly to `127.0.0.1` (`TRUSTED_HOSTS=["localhost", "127.0.0.1"]`). Both locally and on Vercel, responses enforce `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, and a strict `Content-Security-Policy`.
- **In-Memory Processing Only:** Uploaded images are never written to disk, EXIF metadata is cleared upon decoding, and tab history is wiped on refresh or tab close. When running locally, keep it on loopback — do not expose the local dev server directly to a public network.
- **Model Scope Limits:** NeuroLens cannot verify that an arbitrary upload is an MRI or detect out-of-distribution scanners/sequences (`DICOM` and `NIfTI` are outside supported formats). Class probabilities are uncalibrated softmax scores, `128 × 128` downsampling can lose small lesions, and the small `Meningioma` screened test count (`25` slices) makes that class sensitive to individual errors.
