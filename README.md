# GestureVerse AI — Baby Action AI

A research-oriented computer vision and Generative AI prototype for recognizing infant body postures from a still image and reviewing short video clips for repeated posture transitions.

The system combines **MediaPipe Pose**, a supervised **Multi-Layer Perceptron (MLP)** classifier, transparent rule-based event checks, and an optional **LLM-based explanation layer**. Each component has a separate responsibility: computer vision extracts pose landmarks, the MLP predicts a posture label, deterministic rules decide whether a clip contains a reviewable candidate, and the language model can explain an already-produced result in plain language.

> **Important — research prototype only:** GestureVerse AI is not a baby monitor and must not be used for medical diagnosis, developmental assessment, emergency response, safety decisions, or unattended childcare. Predictions may be incorrect. The supplied model's dataset terms restrict its use to non-commercial research, teaching, scientific publication, and personal experimentation. Review all dataset and model terms before redistribution or any deployment.

---

## Contents

- [Project overview](#project-overview)
- [Features](#features)
- [How it works](#how-it-works)
- [Supported posture labels](#supported-posture-labels)
- [Model and evaluation](#model-and-evaluation)
- [Technology stack](#technology-stack)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Running the application](#running-the-application)
- [Inference API](#inference-api)
- [Privacy and data handling](#privacy-and-data-handling)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Tests and validation](#tests-and-validation)
- [Dataset and attribution](#dataset-and-attribution)

## Project overview

The goal of GestureVerse AI is to demonstrate how pose-based machine learning and Generative AI can be combined in a clearly separated pipeline.

1. A user uploads a photo or a short video clip through the web interface.
2. MediaPipe Pose estimates body landmarks from each analyzed image.
3. The landmarks are converted into a normalized 51-dimensional feature vector.
4. A trained MLP predicts one of five posture classes or returns `unknown` when the evidence is insufficient.
5. For a video clip, a deterministic event rule checks a sequence of sampled predictions for a supported posture transition.
6. If enabled and configured, an LLM turns the structured result into a short natural-language explanation. It does not perform the visual classification or decide whether an event qualifies.

## Features

### Still-image posture analysis

- Upload a JPEG, PNG, or WebP image.
- Extract a single pose using MediaPipe Pose.
- Classify the detected pose using the supplied MLP checkpoint.
- Display the predicted posture and model scores.
- Return `unknown` when a usable pose cannot be detected or confidence is below the configured threshold.
- Apply narrowly defined pose-geometry safeguards for selected clear posture patterns.

Each photo is analyzed independently. The current photo workflow does not retain probabilities from previous uploads and does not apply temporal smoothing.

### Short-clip event review

- Accept MP4 and WebM clips from **2.5 to 20 seconds**, with a maximum upload size of **50 MB**.
- Keep the original video in the browser.
- Sample up to eight compressed frames and submit them sequentially for image inference.
- Evaluate a candidate transition using a conservative, explicit evidence rule.
- Show a local demo inbox preview when a qualifying candidate is found.

A candidate requires at least two consecutive **model-only** samples before and two after a supported posture change, with each raw model score at or above `0.70`. Unknown, ambiguous, weak, geometry-overridden, and long-gap samples break the evidence chain. This rule is a demonstration safeguard; it has not been validated as a reliable event detector.

The interface may also include a clearly labeled simulated example. A simulated walkthrough is not a real video analysis or model prediction.

### Optional Generative AI explanation

The optional language layer can turn a structured prediction into a short explanation. It receives text fields such as the predicted label and score—not the uploaded photo or video. The LLM cannot alter the classifier's result, qualify a video event, or trigger an alert. A deterministic text fallback is used when the language model is unavailable.

### Demo-only alert preview

The application can display a local preview for a qualifying clip event. It does **not** send push notifications, SMS messages, emails, or parent-account messages. It does not run continuously or monitor in the background.

## How it works

```text
                 STILL PHOTO
                      |
                      v
             MediaPipe Pose
             (body landmarks)
                      |
                      v
          Landmark selection and
             normalization
                      |
                      v
           51-dimensional vector
                      |
                      v
             Trained MLP
            (5-class output)
                      |
                      v
          Confidence / unknown
                handling
                      |
             +--------+---------+
             |                  |
             v                  v
        Photo result       Structured result
                                |
                                v
                       Optional LLM explanation
                                |
                                v
                         Explanation in UI


                 SHORT VIDEO
                      |
                      v
             Browser-side sampling
                (up to 8 frames)
                      |
                      v
             Sequential image inference
                      |
                      v
              Ordered pose results
                      |
                      v
          Deterministic transition rule
                      |
                      v
             Local demo preview
```

### Pose feature representation

The classifier uses 17 selected 2D body joints. For each joint, the feature vector contains:

- normalized X coordinate;
- normalized Y coordinate;
- visibility score.

The X/Y coordinates are hip-centered and scale-normalized. This produces **34 coordinate values + 17 visibility values = 51 input features**.

### Classifier architecture

The supplied checkpoint uses a two-hidden-layer normalized MLP:

```text
Input: 51 features
    |
Linear(51 -> 128)
LayerNorm(128)
GELU
Dropout(0.25)
    |
Linear(128 -> 96)
LayerNorm(96)
GELU
Dropout(0.20)
    |
Linear(96 -> 5 classes)
```

## Supported posture labels

| Label | Meaning |
|---|---|
| `supine` | Lying on the back |
| `prone` | Lying on the tummy |
| `sitting` | Sitting posture |
| `standing` | Standing posture |
| `all-fours` | Supported on hands and knees |
| `unknown` | No sufficiently reliable supported prediction |

A still image can indicate a body posture, but it cannot establish that a baby is moving or crawling. The system detects a person pose; it does not independently verify that the person in the image is an infant.

## Model and evaluation

The supplied MLP was trained using the public **InfActPrimitive pose-only release**. The source release contains pose annotations rather than raw RGB infant photographs or videos.

Reported validation results for the included checkpoint:

| Metric | Result |
|---|---:|
| Training samples | 9,600 |
| Validation samples | 9,307 |
| Frame accuracy | 64.21% |
| Balanced accuracy | 55.45% |
| Mean confidence | 77.87% |

Per-class validation recall:

| Class | Recall |
|---|---:|
| Supine | 77.31% |
| Prone | 62.55% |
| Sitting | 31.57% |
| Standing | 38.94% |
| All-fours | 66.88% |

**How to interpret these numbers:** the validation set is imbalanced toward supine and prone examples. Mean confidence is not accuracy, and the reported metrics are not a guarantee of performance on arbitrary photos, videos, webcams, or different camera setups. Sitting and standing have notably weaker recall in this evaluation.

The default unknown-confidence threshold is `0.56`. The displayed softmax scores are relative model outputs, not calibrated probabilities.

## Technology stack

| Area | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite |
| Styling and UI | Tailwind CSS, Radix UI, Lucide |
| Backend | Node.js, Express, tRPC |
| Computer vision | MediaPipe Pose |
| Machine learning | Python, PyTorch, NumPy |
| Inference service | FastAPI, Uvicorn |
| Video processing in UI | Browser video and canvas APIs |
| Generative AI | Optional server-side LLM integration |
| Testing | Vitest, Python unittest |

## Project structure

```text
GestureVerse/
├── client/                  # React + TypeScript frontend
│   ├── public/              # Static assets
│   └── src/                 # Pages, components, hooks and styles
├── server/                  # Node/Express/tRPC backend
│   ├── _core/               # Server infrastructure and integrations
│   ├── eventSummary.ts      # Structured event-summary handling
│   ├── generateExplanation.ts
│   ├── inferenceProxy.ts    # Proxy to the Python inference API
│   └── promptEngineering.ts # Explanation prompt construction
├── shared/                  # Shared types and constants
├── models/
│   ├── infant_pose_mlp.pt   # Trained classifier checkpoint
│   ├── labels.json          # Class labels
│   ├── metrics.json         # Validation metrics
│   ├── training_history.json
│   └── pose_landmarker_lite.task
├── tests/                   # Python tests
├── data/                    # Dataset instructions (raw dataset not included)
├── inference_api.py         # FastAPI image-inference service
├── train_public.py          # Training script
├── requirements.txt         # Python dependencies
├── package.json             # Node scripts and dependencies
└── README.md
```

Some supporting files and folders may be present in the repository but are omitted from this overview.

## Getting started

### Prerequisites

Install the following:

- **Node.js 20 or newer**
- **pnpm 10.4.1** (the project pins this package-manager version)
- **Python 3.10–3.14**
- **pip**

Check your installed versions:

```bash
node --version
pnpm --version
python --version
```

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_PROJECT_DIRECTORY>
```

Replace the placeholders with your repository URL and the directory created by Git.

### 2. Install frontend and backend dependencies

```bash
pnpm install
```

### 3. Create a Python virtual environment

**Windows (PowerShell):**

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The Python dependencies include MediaPipe, PyTorch, NumPy, FastAPI, Uvicorn, Pillow, and the multipart upload support used by the API.

> **MediaPipe note:** the dependency file documents the supported MediaPipe version range and the required pose task bundle. The repository's `models/pose_landmarker_lite.task` is included in this research archive. If it is missing from your checkout, download the official Lite Pose Landmarker task bundle and place it at that exact path.

### 4. Start the Python inference API

Open a terminal in the project root.

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
python -m uvicorn inference_api:app --host 127.0.0.1 --port 8000
```

**macOS / Linux:**

```bash
source .venv/bin/activate
uvicorn inference_api:app --host 127.0.0.1 --port 8000
```

The API loads the trained checkpoint and MediaPipe task bundle during startup. Keep this terminal running.

### 5. Start the web application

Open a second terminal in the project root:

```bash
pnpm dev
```

Open the local URL shown by the Vite/server terminal. In the default configuration, the application is available at:

```text
http://localhost:3000
```

The website proxies image-inference requests to the Python service at `http://127.0.0.1:8000` by default.

To use a different inference-service address, set `INFERENCE_API_URL` in the server environment before starting the web application.

## Running the application

1. Start the Python inference API.
2. Start the web application.
3. Open the local website in your browser.
4. Select the photo-analysis or clip-review workflow.
5. Upload a supported image or video.
6. Review the predicted posture, confidence information, and any applicable explanation or demo event preview.

For best pose extraction, use a well-lit image with the person's head, shoulders, hips, and relevant supporting limbs visible. Cropping, occlusion, unusual camera angles, clothing, and lighting can reduce landmark quality.

## Inference API

The Python service is implemented in `inference_api.py`.

### Health check

```http
GET /health
```

Example:

```bash
curl http://127.0.0.1:8000/health
```

This endpoint reports whether the model and pose task have loaded.

### Analyze an image

```http
POST /analyze
Content-Type: multipart/form-data
```

The request contains an image file in the `file` form field.

Example:

```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -F "file=@/path/to/image.jpg"
```

The service accepts JPEG, PNG, and WebP images. The API upload limit is 50 MB; the browser photo interface applies a lower 15 MB limit.

The website exposes the corresponding same-origin routes:

- `GET /api/infer/health`
- `POST /api/infer`

## Configuration

The Python inference service supports these environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_PATH` | `models/infant_pose_mlp.pt` | Path to the trained MLP checkpoint |
| `POSE_TASK_PATH` | `models/pose_landmarker_lite.task` | Path to the MediaPipe task bundle |
| `CONFIDENCE_THRESHOLD` | `0.56` | Minimum model score used for the normal known-label decision |
| `HOST` | `127.0.0.1` in `run_api.sh` | Host used by the helper script |
| `PORT` | `8000` in `run_api.sh` | Port used by the helper script |
| `INFERENCE_API_URL` | `http://127.0.0.1:8000` | Internal inference API target used by the web server |

Example (macOS/Linux):

```bash
export CONFIDENCE_THRESHOLD=0.56
export MODEL_PATH=models/infant_pose_mlp.pt
uvicorn inference_api:app --host 127.0.0.1 --port 8000
```

Example (Windows PowerShell):

```powershell
$env:CONFIDENCE_THRESHOLD = "0.56"
$env:MODEL_PATH = "models/infant_pose_mlp.pt"
python -m uvicorn inference_api:app --host 127.0.0.1 --port 8000
```

The older live-camera `SMOOTHING_WINDOW` setting is obsolete and has no effect in the current still-photo workflow.

## Privacy and data handling

- Uploaded photos are sent through the website's same-origin API proxy to the inference service.
- The inference service processes the photo in memory and does not save the image.
- The optional explanation endpoint receives structured text fields, not the photo or video.
- The original video remains in the browser; sampled frames are temporary and are not stored by the clip-review workflow.
- The event preview is local to the application and is not a delivered notification.

These statements describe the current application workflow. They should not be interpreted as a guarantee about browser extensions, hosting infrastructure, server logs, or any deployment environment added later.

## Limitations and responsible use

This project is an educational and research demonstration, not a clinically validated system.

- The public training release contains pose annotations, not the raw RGB infant images used by a typical camera.
- Live-photo performance depends on MediaPipe successfully detecting a usable pose and may differ substantially from offline validation.
- The system does not verify the subject's age or identity.
- A still image cannot establish motion, crawling, intent, wellbeing, or danger.
- 2D landmarks may not reliably distinguish supine from prone in ambiguous views; the service may withhold a prediction.
- Occluded, cropped, low-light, or unusual poses can result in `unknown` or an incorrect label.
- The clip event rule has not been validated for event-level accuracy, false-alert rate, or alert latency.
- No actual parent notification or background monitoring is implemented.
- The LLM explanation is generated language, not a second model prediction or an expert assessment.

Do not rely on this application to make childcare, health, or emergency decisions. Any future real-world evaluation would require appropriately consented and representative data, person-held-out testing, privacy and security review, and independent validation of both posture classification and event detection.

## Training the model

The included checkpoint can be used for inference without retraining. To reproduce training, first obtain the dataset from its official source. The raw dataset is not included in this repository.

The training script expects the pickle at:

```text
data/infactprimitive/InfActPrimitive/2d/InfAct_plus.pkl
```

Install the Python dependencies, then run:

```bash
python train_public.py \
  --data data/infactprimitive/InfActPrimitive/2d/InfAct_plus.pkl \
  --out models \
  --epochs 50 \
  --max-frames-per-sequence 24
```

On Windows PowerShell, run the command on one line or use PowerShell's backtick for line continuation.

Expected outputs:

| File | Description |
|---|---|
| `models/infant_pose_mlp.pt` | Best validation checkpoint |
| `models/labels.json` | Class-label order |
| `models/metrics.json` | Accuracy, balanced accuracy, class report, and confusion matrix |
| `models/training_history.json` | Training history by epoch |

The reported checkpoint run sampled 24 frames per sequence and selected the best checkpoint using balanced accuracy. Re-training may produce different metrics depending on the data, environment, and training configuration.

## Tests and validation

Run the project checks from the repository root:

```bash
pnpm run check
pnpm test
pnpm run build
```

Run the Python tests:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

These commands check TypeScript types, run the frontend/server test suite, build the web application, and run the Python unit tests respectively.

## Dataset and attribution

The model was trained using the public **InfActPrimitive** pose-only release.

- Official repository: [Video-Based Infant Action Recognition](https://github.com/ostadabbas/Video-Based-Infant-Action-Recognition)
- Dataset download: [InfActPrimitive public release](https://drive.google.com/file/d/1TiuTul5b5XtJgKZeOCnrAH8WKmxb6Rld/view?usp=sharing)

The raw dataset is not redistributed in this project archive. The official project describes restrictions for non-commercial research, teaching, scientific publication, and personal experimentation, and states that the data is not intended for diagnosis or product incorporation. Review the official terms and all third-party model/task licenses before using or redistributing the project.

---

## Project status

GestureVerse AI is a capstone/research prototype. Its current scope is still-photo posture estimation, short-clip posture-transition demonstration, and optional text explanation. It is not a production monitoring or notification system.
