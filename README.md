---
title: AccentAura - English Accent Identifier
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# AccentAura — English Accent Identifier

A Flask web app that records a short English sample in the browser, extracts acoustic features and returns the most likely English accent among seven categories.

## Overview and status

AccentAura is an academic/demo classifier, not a production speech-recognition service. It runs a traditional machine-learning pipeline over hand-engineered audio features — no speech-to-text and no generative model. The saved model and its evaluation metrics are included in `models/`.

The interface records audio with the browser MediaRecorder API, uploads it to the Flask API, and shows a ranked prediction with confidence, audio-quality information and the phonetic traits associated with the top accent.

## Features

- Browser recording with playback, re-record and an audio-quality gate
- Acoustic processing with librosa and ffmpeg: silence trimming, normalisation, resampling and duration checks
- 220-dimensional feature vector per audio window (MFCCs and deltas, spectral features, chroma, log-mel statistics)
- Standardised Random Forest classification over seven accent classes
- Top-three ranked predictions with confidence scores and a low-confidence warning
- Educational accent profiles with representative audio samples from the Speech Accent Archive
- Model-info endpoint exposing the saved cross-validation metrics and dataset attribution
- Flask API, Gunicorn container and Netlify/Render deployment configuration

## Architecture

```mermaid
flowchart LR
  browser[Browser SPA<br/>frontend/] -->|POST /api/predict-accent<br/>audio blob| flask[Flask app<br/>backend/app.py]
  flask --> processor[AudioProcessor<br/>librosa + ffmpeg<br/>validate, trim, normalise]
  processor --> features[FeatureExtractor<br/>220 acoustic features]
  features --> scaler[StandardScaler<br/>models/scaler.joblib]
  scaler --> model[Random Forest<br/>models/accent_classifier.joblib]
  model --> response[Ranked accents<br/>confidence + quality]
  flask --> accents[/api/accents<br/>accent metadata/]
  flask --> modelinfo[/api/model-info<br/>saved metrics/]
  flask --> samples[/api/sample-audio/:id<br/>Speech Accent Archive/]
```

Audio files are processed from a temporary upload directory and are not intended to be retained. In exhibition mode, `POST /api/reset-session` deletes temporary recordings.

## Model and dataset

The committed `models/metrics.json` describes the current artifact:

| Item | Value |
| --- | --- |
| Model | Random Forest |
| Classes | American, Australian, British, Indian, Irish, Pakistani, Scottish |
| Samples / speakers | 430 samples from 55 unique speakers |
| Features | 220 acoustic features |
| Validation | 5-fold StratifiedGroupKFold split by speaker |
| Accuracy | **24.19%** |
| Dataset | Speech Accent Archive, George Mason University |
| Dataset licence | CC BY-NC-SA 4.0 |

The accuracy is low in absolute terms: with seven balanced classes, chance is about 14%. Treat predictions as an educational demonstration of an acoustic pipeline, not as a reliable accent detector. The saved metrics are served by `GET /api/model-info` and should be quoted instead of any hand-written performance claim.

## Tech stack

- Python 3.11, Flask, Gunicorn
- librosa, soundfile, NumPy, pandas, SciPy
- scikit-learn, joblib
- Vanilla JavaScript, HTML and CSS frontend
- Docker, Hugging Face Spaces, Render and Netlify configuration

## Prerequisites

- Python 3.11 (matches the Docker image)
- `ffmpeg` on the host for browser recordings in WebM/Opus or other compressed formats
- `libsndfile` (usually available through `soundfile` wheels; the Docker image installs it)
- A modern browser with microphone access

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m backend.app
```

Open <http://localhost:5000>. The Flask app reads `PORT` (default `5000`). If port 5000 is busy, run `PORT=5050 python -m backend.app`.

### Docker

```bash
docker build -t accentaura .
docker run --rm -p 7860:7860 accentaura
```

Open <http://localhost:7860>. The container runs Gunicorn as a non-root user and uses port `7860` to match Hugging Face Spaces.

## Usage

1. Open the site and allow microphone access.
2. Record roughly 8–30 seconds of natural English speech.
3. Review the playback and audio-quality information.
4. Submit the recording to get a ranked accent prediction and the associated phonetic features.
5. Use the explore section to compare accent profiles and listen to dataset samples.

## API

| Route | Method | Purpose |
| --- | --- | --- |
| `/api/health` | GET | Health check (`{"status":"ok"}`) |
| `/api/accents` | GET | Seven accent profiles and class names |
| `/api/model-info` | GET | Saved model metrics and dataset disclosure |
| `/api/predict-accent` | POST | Multipart audio upload; returns ranked predictions |
| `/api/playback/<filename>` | GET | Play a temporary uploaded recording |
| `/api/sample-audio/<speaker_id>` | GET | Serve a Speech Accent Archive sample |
| `/api/reset-session` | POST | Delete temporary recordings (exhibition mode) |

## Project structure

```text
backend/
  app.py                 Flask routes and static serving
  config.py              Paths, audio parameters, accent metadata, thresholds
  audio_processor.py     Format handling, validation, silence trimming, normalisation
  feature_extractor.py   MFCC, delta, spectral, chroma and log-mel features
  accent_classifier.py   Model loading and prediction
  model_training.py      Dataset build, cross-validation, artifact export
frontend/                SPA served by Flask (HTML, CSS, JS)
models/                  Trained model, scaler, label encoder and metrics
dataset/
  raw_audio/             Speech Accent Archive samples
  extracted_features.csv Cached feature table
  scan_speakers.py       Speaker metadata helper
netlify.toml             Static frontend deployment with API proxy
render.yaml              Render Docker deployment
Dockerfile, Procfile     Container and process definitions
```

## Environment variables

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `PORT` | No | `5000` local, `7860` Docker | HTTP port |
| `ACCENTAURA_TEMP_DIR` | No | `temp_recordings/` | Writable directory for temporary uploads |

No API keys or secrets are required. Uploads are limited to 32 MB by the Flask app.

## Training

To rebuild the feature table and model artifacts:

```bash
python -m backend.model_training
```

The script downloads any missing Speech Accent Archive audio into `dataset/raw_audio/`, extracts features, compares SVM and Random Forest with speaker-grouped cross-validation, and writes the best model plus `models/metrics.json`. It requires network access for missing audio and can take several minutes.

## Verification

There is no automated test suite. Practical checks:

```bash
python -m py_compile backend/*.py
curl http://localhost:5000/api/health
curl http://localhost:5000/api/model-info
```

For the container path, `docker build` and a request to `/api/health` are the verification steps. A prediction requires a real audio upload and a microphone-capable browser.

## Limitations

- Low cross-validated accuracy (24.19% over seven classes); predictions are often uncertain and should not be treated as authoritative.
- The dataset is licensed CC BY-NC-SA 4.0 and is suitable for non-commercial academic use only.
- The model is trained on a small, speaker-limited sample; accents outside the seven classes are still forced into one of them.
- The Netlify configuration expects a deployed Render backend at `accentaura-identifier.onrender.com`; update `netlify.toml` and `_redirects` if your backend hostname differs.
- The root `index.html`, `css/` and `js/` are a static copy identical to `frontend/`; Flask serves `frontend/`.
- Temporary uploads are written to disk and only cleaned per request or by an explicit reset call.

## Deployment

- **Hugging Face Spaces:** the README front matter selects the Docker SDK on port `7860`; the provided Dockerfile is compatible.
- **Render:** `render.yaml` defines a Docker web service with health check `/api/health`.
- **Netlify:** `netlify.toml` publishes the static frontend and proxies `/api/*` to the Render service. Deploy the Render backend first or update the proxy hostname.

## Attribution

Dataset: [Speech Accent Archive](https://accent.gmu.edu/), George Mason University, licensed CC BY-NC-SA 4.0. Built as an academic acoustic-classification project.
