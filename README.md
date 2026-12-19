<a id="top"></a>

<div align="center">

# ✍️ Handwritten Digit, Character & Automated Form Recognition System

**An end-to-end computer vision & deep learning pipeline that cleans scanned handwritten pages, segments digits, characters, and text lines, and turns messy forms and notes into structured data.**

<p>
  <a href="https://colab.research.google.com/github/OmegaVariant999/Handwritten-Recognition-System/blob/main/notebooks/Project7_Colab_AllInOne.ipynb">
    <img src="https://img.shields.io/badge/Open%20in%20Colab-One--File%20Notebook-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/PyTorch-HandwritingCNN-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/OpenCV-Vision%20Pipeline-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/Hugging%20Face-TrOCR-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="TrOCR" />
</p>

<p>
  <img src="https://img.shields.io/badge/MNIST%20Accuracy-99.74%25-16A34A?style=flat-square" alt="MNIST 99.74%" />
  <img src="https://img.shields.io/badge/EMNIST%20Balanced-90.23%25-2563EB?style=flat-square" alt="EMNIST Balanced 90.23%" />
  <img src="https://img.shields.io/badge/OCR%20Engine-3--Tier%20Hybrid-7C3AED?style=flat-square" alt="3-Tier Hybrid OCR" />
  <img src="https://img.shields.io/badge/Automated%20Tests-25%20pytest-0F766E?style=flat-square" alt="25 pytest tests" />
  <img src="https://img.shields.io/badge/Exports-JSON%20%7C%20CSV%20%7C%20TXT%20%7C%20PNG-334155?style=flat-square" alt="Exports" />
</p>

<p>
  <a href="#sample-showcase">Showcase</a> ·
  <a href="#system-architecture">Architecture</a> ·
  <a href="#key-capabilities">Features</a> ·
  <a href="#datasets--verified-benchmarks">Benchmarks</a> ·
  <a href="#rest-api-endpoints">API</a> ·
  <a href="#how-to-run">Quick Start</a> ·
  <a href="#exam--viva-quick-revision">Viva Notes</a>
</p>

</div>

---

## Highlights at a Glance

| Result | Metric | Scope |
| :---: | :---: | :--- |
| **99.74%** | MNIST Test Accuracy | `99.74%` Macro F1 across `10,000` isolated digit samples (`0–9`) |
| **90.23%** | EMNIST Balanced Accuracy | `90.11%` Macro F1 across `18,800` samples (`47` alphanumeric classes) |
| **3-Tier** | Hybrid OCR Pipeline | Domain-specific `HandwritingCNN` (`Digit` & `Char`) + `TrOCR` Transformer |
| **25** | Automated Tests | Unit & live Starlette API integration suite via `pytest` |

---

## Academic Details

| Field | Details |
| :--- | :--- |
| **Candidate Name** | **SOUMYAJIT MAITY** |
| **Student Code** | `BWU/BCA/23/750` |
| **Registration Number** | `23013001561 of 2023-2024` |
| **Roll Number** | `23010346701` |
| **Programme** | Bachelor of Computer Applications (Honours) |
| **Semester** | `7th` |

---

## Project Objective

Build an automated, end-to-end handwritten document processing system that:

1. **Cleans & Enhances** — Crops paper boundaries, removes uneven lighting/shadows, denoises, binarizes, deskews, and suppresses bleed-through ink.
2. **Routes & Aligns** — Automatically classifies incoming pages as **4-fiducial structured forms**, **bordered Brainware exam cover sheets**, or **unstructured handwritten notes**.
3. **Segments & Recognizes** — Extracts digits, block letters, and cursive lines using a **3-tier hybrid recognition engine** combining PyTorch CNNs with IAM-domain Transformer OCR.
4. **Exports Clean Results** — Delivers structured **JSON / CSV / TXT** transcriptions alongside **CamScanner-grade Clean PNG** outputs through a browser UI, Starlette REST API, Streamlit app, and 1-file Google Colab notebook.

---

## Sample Showcase

The pipeline handles real-world capture degradation (tilt, uneven shadows, speckle noise) and aligns structured cover sheets before extracting every field into typed JSON/CSV.

<table>
  <tr>
    <th align="center" width="50%">Degraded Input — Tilted &amp; Shadowed Scan</th>
    <th align="center" width="50%">Clean Reference Form — Aligned Layout</th>
  </tr>
  <tr>
    <td align="center">
      <img src="data/sample_forms/sample_tilted_shadow.png" alt="Tilted and shadowed handwritten form sample" width="100%" />
      <br /><sub><code>data/sample_forms/sample_tilted_shadow.png</code></sub>
    </td>
    <td align="center">
      <img src="data/sample_forms/sample_clean.png" alt="Clean handwritten exam cover form sample" width="100%" />
      <br /><sub><code>data/sample_forms/sample_clean.png</code></sub>
    </td>
  </tr>
</table>

<details>
<summary><strong>Preview Extracted Ground-Truth JSON (<code>sample_clean_ground_truth.json</code>)</strong></summary>

```json
{
  "Name": "SHOMBHUNATH KARAN",
  "Registration_Number": "23013001548 of 2023-2024",
  "Roll_Number": "23010346688",
  "Programme": "Bachelor of Computer Applications (Honours)",
  "Semester": "7th",
  "Gender": "Male",
  "Date": "10/12/2026",
  "Course_Code": "BCA77207 (Pr)",
  "Course_Name": "Image Processing"
}
```

</details>

---

## System Architecture

```mermaid
flowchart LR
    A["1. Raw Scan / Camera Photo"] --> B["2. CamScanner Crop & Cleanup\n(OpenCV Preprocessing)"]
    B --> C{"3. Document Router"}

    C -- "4-Fiducial Form" --> D1["Fiducial Homography Warp"]
    C -- "Brainware Cover Sheet" --> D2["Border Warp + Blue Ink Mask"]
    C -- "Handwritten Notes" --> D3["Ruled-Line Removal + Line Split"]

    subgraph OCR["4. Hybrid 3-Tier OCR Engine"]
        direction TB
        E1["Tier 1: DigitCNN (MNIST, 10 classes)"]
        E2["Tier 2: CharCNN (EMNIST, 47 classes)"]
        E3["Tier 3: TrOCR (IAM Cursive Lines)"]
    end

    D1 --> OCR
    D2 --> OCR
    D3 --> OCR

    OCR --> F["5. Post-Processing & Formatting\n(Dates, Course Codes, Spell Cleanup)"]
    F --> G["6. Exports\nJSON · CSV · TXT · Clean PNG"]

    classDef input fill:#e0f2fe,stroke:#0284c7,color:#0f172a
    classDef route fill:#fef3c7,stroke:#d97706,color:#0f172a
    classDef ocr fill:#ede9fe,stroke:#7c3aed,color:#0f172a
    classDef output fill:#dcfce7,stroke:#16a34a,color:#0f172a

    class A,B input
    class C,D1,D2,D3 route
    class E1,E2,E3 ocr
    class F,G output
```

### 3-Tier Hybrid Recognition Strategy

| Tier | Model / Checkpoint | Target Input | Why It Exists |
| :---: | :--- | :--- | :--- |
| **Tier 1** | `HandwritingCNN` (`models/digit_cnn.pt`) | Isolated numeric cells (`0–9`, e.g., Roll grids) | Prevents `0/O` & `1/I` confusion with **99.74%** accuracy |
| **Tier 2** | `HandwritingCNN` (`models/char_cnn.pt`) | Segmented single block glyphs (`47` classes) | Fast CPU/GPU inference with **90.23%** accuracy & logit masking |
| **Tier 3** | `microsoft/trocr-small-handwritten` | Connected cursive words, punctuation `( ) / -`, notes | Handles unconstrained multi-word lines via `560px` word chunking |

---

## Key Capabilities

<table>
  <tr>
    <td width="50%" valign="top">

### Image Preprocessing
<code>src/preprocessing.py</code>

- Morphological shadow/illumination division (`remove_uneven_illumination`)
- Configurable denoising: `bilateral`, `median`, `nlm`, `gaussian`
- Thresholding modes: `adaptive`, `sauvola`, `otsu` + speck removal
- Auto paper & watermark cropping (`extract_paper_page`)
- Dual-threshold bleed-through hysteresis (`clean_notes_ink`)
- Blue-pen extraction (`extract_colored_ink`) & projection-profile deskew

</td>
    <td width="50%" valign="top">

### Alignment & Segmentation
<code>src/segmentation.py</code> · <code>src/template_router.py</code>

- 4-fiducial & border homography via `cv2.getPerspectiveTransform`
- Structural cover-sheet verification (`verify_brainware_signature`)
- Projection-valley line splitting across overlapping `g`/`y`/`p` descenders
- Vertical mark merging (dots over `i`/`j`) & touching-glyph splitting
- Aspect-preserving `20×20` centering inside `28×28` canvas

</td>
  </tr>
  <tr>
    <td width="50%" valign="top">

### Hybrid Inference & Post-Processing
<code>src/inference.py</code> · <code>src/sequence_ocr.py</code> · <code>src/postprocess.py</code>

- Compact `HandwritingCNN` (`ConvBlock` `1 → 32 → 64 → 128` + `BatchNorm` + Dropout)
- Field-type `-inf` logit masking (`digits` / `alpha` / `alphanumeric`)
- Wide-line word chunking (`560px`) for sharp `TrOCR` decoding
- Structured formatters for dates (`DD/MM/YYYY`) and course codes

</td>
    <td width="50%" valign="top">

### Web UI, REST API & Colab
<code>server.py</code> · <code>web/</code> · <code>app.py</code> · <code>notebooks/</code>

- Modern glass-styled **Document Scan** web frontend with mobile support
- Webcam capture, single/batch upload & 5-stage image inspection
- One-click **Clean PNG** view/download + editable **JSON / CSV / TXT** exports
- Optional Streamlit dashboard (`app.py`) & standalone T4 Colab notebook

</td>
  </tr>
</table>

---

## Datasets & Verified Benchmarks

| Dataset | Scope in System | Model Tier | Samples | Epochs | Verified Result |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **MNIST** | Isolated digits (`0–9`) | `HandwritingCNN` (`digit_cnn.pt`) | `10,000` | `15` | **99.74% Acc** · `99.74%` Macro F1 · Best Val `99.68%` |
| **EMNIST Balanced** | Alphanumeric + distinct lowercase (`47` classes) | `HandwritingCNN` (`char_cnn.pt`) | `18,800` | `20` | **90.23% Acc** · `90.11%` Macro F1 · Best Val `90.22%` |
| **IAM Handwriting** | Cursive words, punctuation & multi-line notes | `microsoft/trocr-small-handwritten` | Pretrained | — | Integrated via `CursiveLineOCR` |

> **Per-class highlights** (from `reports/metrics/*.json`):
> - **MNIST:** Digit `0` reaches **100.0% recall**; digit `7` reaches **100.0% precision**; every digit class scores **≥ 99.60% F1**.
> - **EMNIST Balanced:** Highest F1 classes include `3` (**99.37%**), `W` (**99.37%**), `E` (**99.13%**), and `M` (**99.13%**).

### MNIST Evaluation Plots

<table>
  <tr>
    <th align="center" width="55%">Training &amp; Validation Curves (15 Epochs)</th>
    <th align="center" width="45%">Normalized Confusion Matrix</th>
  </tr>
  <tr>
    <td align="center">
      <img src="reports/figures/mnist_training_curves.png" alt="MNIST training and validation curves" width="100%" />
    </td>
    <td align="center">
      <img src="reports/figures/mnist_confusion_matrix.png" alt="MNIST normalized confusion matrix" width="100%" />
    </td>
  </tr>
</table>

### EMNIST Balanced Evaluation Plots

<table>
  <tr>
    <th align="center" width="55%">Training &amp; Validation Curves (20 Epochs)</th>
    <th align="center" width="45%">Normalized Confusion Matrix (47 Classes)</th>
  </tr>
  <tr>
    <td align="center">
      <img src="reports/figures/emnist_balanced_training_curves.png" alt="EMNIST Balanced training and validation curves" width="100%" />
    </td>
    <td align="center">
      <img src="reports/figures/emnist_balanced_confusion_matrix.png" alt="EMNIST Balanced normalized confusion matrix" width="100%" />
    </td>
  </tr>
</table>

<details>
<summary><strong>Inspect Sample Misclassification Grids (MNIST &amp; EMNIST Balanced)</strong></summary>

<table>
  <tr>
    <th align="center" width="50%">MNIST Sample Errors</th>
    <th align="center" width="50%">EMNIST Balanced Sample Errors</th>
  </tr>
  <tr>
    <td align="center">
      <img src="reports/figures/mnist_errors.png" alt="MNIST sample misclassifications" width="100%" />
    </td>
    <td align="center">
      <img src="reports/figures/emnist_balanced_errors.png" alt="EMNIST Balanced sample misclassifications" width="100%" />
    </td>
  </tr>
</table>

</details>

---

## REST API Endpoints

Served by **Starlette + Uvicorn** via `server.py` (default `http://127.0.0.1:8000`):

| Method | Endpoint | Purpose |
| :---: | :--- | :--- |
| `GET` | `/` | Serves the interactive **Document Scan** web frontend |
| `GET` | `/api/health` | Service status & loaded model readiness |
| `POST` | `/api/reload-models` | Hot-reload trained CNN checkpoints from `models/` |
| `POST` | `/api/scan` | Process a single uploaded form or handwritten note |
| `POST` | `/api/scan-batch` | Batch-process multiple documents in one request |
| `POST` | `/api/scan-synthetic` | Run the pipeline on built-in synthetic demo forms |
| `GET` | `/api/blank-form` | Download the printable blank template form |
| `GET` | `/api/reports` | Return evaluation metrics & figure metadata |

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Language** | Python `3.12` |
| **Deep Learning & OCR** | `torch`, `torchvision`, `transformers` (`microsoft/trocr-small-handwritten`), `sentencepiece`, `huggingface_hub` |
| **Computer Vision** | `opencv-python`, `numpy`, `scipy`, `pillow` |
| **Evaluation & Plots** | `scikit-learn`, `matplotlib`, `seaborn`, `pandas` |
| **Backend & UI** | `starlette`, `uvicorn`, `python-multipart`, HTML5 / CSS3 / Vanilla JS, `streamlit` |
| **Testing** | `pytest` (`25` unit & API integration tests) |

---

## Repository Structure

```text
Handwritten-Recognition-System/
├── blueprints/                      # Form layout blueprint definitions
│   ├── registration_card.json
│   └── university_cover.json
├── data/
│   ├── form_templates/              # Active form templates (JSON)
│   │   ├── brainware_exam_cover.json
│   │   └── student_form.json
│   └── sample_forms/                # Printable blank form, sample scans & ground truths
├── models/
│   ├── digit_cnn.pt                 # Trained MNIST HandwritingCNN weights
│   ├── char_cnn.pt                  # Trained EMNIST Balanced HandwritingCNN weights
│   └── class_mappings.json
├── notebooks/
│   ├── Project7_Colab_AllInOne.ipynb  # Standalone 1-file Google Colab notebook
│   └── train_colab.ipynb              # Colab GPU training notebook
├── reports/
│   ├── figures/                     # Confusion matrices, training curves & error grids
│   └── metrics/                     # Verified evaluation & training history JSONs
├── src/
│   ├── config.py                    # Centralized paths & pipeline hyperparameters
│   ├── preprocessing.py             # Shadow removal, denoising, thresholding & deskew
│   ├── segmentation.py              # Perspective warp, ruled-line removal & glyph split
│   ├── template_router.py           # Automatic form vs. cover sheet vs. notes routing
│   ├── dataset.py                   # MNIST / EMNIST loaders & orientation fix
│   ├── model.py                     # HandwritingCNN & safe checkpoint serialization
│   ├── train.py                     # Training loop & checkpointing
│   ├── evaluate.py                  # Metrics, confusion matrix & error grid generation
│   ├── inference.py                 # Batch inference with field-type logit masking
│   ├── sequence_ocr.py              # CursiveLineOCR wrapper (TrOCR + word chunking)
│   ├── postprocess.py               # Field & notes formatting cleanup
│   ├── form_generator.py            # Synthetic form rendering & ground truth creation
│   └── form_processor.py            # End-to-end document orchestration & exports
├── tests/                           # 25 automated unit & live API integration tests
├── web/                             # Glass-styled Starlette frontend (HTML / CSS / JS)
├── app.py                           # Optional Streamlit dashboard
├── server.py                        # Starlette REST API & static file server
├── start.ps1                        # Clean Windows PowerShell launcher (port 8000)
├── requirements.txt
└── pytest.ini
```

---

## How to Run

### Option 1 — Run Locally (Web App + REST API)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Document Scan Web UI at http://127.0.0.1:8000
.\start.ps1
```

Additional commands:

```powershell
# Run the full test suite (25 tests)
.\.venv\Scripts\pytest.exe -v

# Launch the alternative Streamlit dashboard
.\.venv\Scripts\streamlit.exe run app.py
```

### Option 2 — Run in Google Colab (1-File Notebook)

1. Open [notebooks/Project7_Colab_AllInOne.ipynb](notebooks/Project7_Colab_AllInOne.ipynb) in Google Colab (**Runtime → T4 GPU**).
2. Run Cells `1–3` to install dependencies and initialize all pipeline modules.
3. In Cell `4`, keep `MODE = "train"` to train on Colab GPU, or set `MODE = "upload"` to upload `models/digit_cnn.pt` and `models/char_cnn.pt`.
4. Run Cells `5–9` to test the built-in synthetic demo or upload your own forms/notes and export **JSON / CSV / TXT / Clean PNG**.

---

## Exam & Viva Quick Revision

<details>
<summary><strong>Click to expand key numbers, design choices & viva answers</strong></summary>

| Topic | Key Answer Summary |
| :--- | :--- |
| **Why `DigitCNN` + `CharCNN` + `TrOCR`?** | `digit_cnn.pt` (`10` classes) prevents `0/O` & `1/I` errors on numbers (**99.74%**), `char_cnn.pt` handles segmented single block letters (**90.23%**), and `TrOCR` handles connected cursive lines & punctuation `( ) / -`. |
| **Why EMNIST Balanced (`47` classes)?** | Merges `15` visually identical upper/lower pairs (`c, i, j, k, l, m, o, p, s, u, v, w, x, y, z`) to avoid label noise, keeping `0–9`, `A–Z`, and `11` distinct lowercase classes (`a, b, d, e, f, g, h, n, q, r, t`). |
| **EMNIST Orientation Fix** | Raw `torchvision` EMNIST images are rotated/flipped; `fix_emnist_orientation()` transposes them upright via `Image.TRANSPOSE`. |
| **`28×28` Glyph Normalization** | Scales the longest glyph edge to `20px` preserving aspect ratio and centers pixel mass at `(14, 14)` inside `28×28` to match MNIST/EMNIST geometry. |
| **Shadow & Bleed-Through Removal** | `MORPH_CLOSE` (`51×51`) + Gaussian blur divides out shadows; `clean_notes_ink()` applies dual-threshold hysteresis (`delta >= 32` core ink vs. `16 <= delta < 32` weak bleed-through). |
| **Form Routing Verification** | Automatically distinguishes 4-fiducial forms, bordered Brainware cover sheets (crest + dividers + 11-cell Roll grid), and unstructured notes. |
| **Logit Domain Masking** | Masks invalid class logits to `-inf` before softmax so `digits` fields never predict letters and `alpha` fields never predict digits. |
| **CNN Backbone (`HandwritingCNN`)** | Three double-`3×3` `ConvBlock` stages (`1 → 32 → 64 → 128` channels) with `BatchNorm`, `ReLU`, `MaxPool2d`, and spatial dropout, followed by `Linear(1152 → 256 → num_classes)`. |

</details>

---

<div align="center">
  <sub>Built by <strong>SOUMYAJIT MAITY</strong> · BCA (Hons), 7th Semester · Brainware University</sub>
  <br />
  <a href="#top">↑ Back to top</a>
</div>
