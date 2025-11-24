# Emotion-aware Voice Assistant — Containerized Gradio App

## Overview
This container runs a Gradio-based voice assistant that:
- transcribes audio with Whisper,
- extracts audio features (MFCC etc.),
- runs text sentiment (Hugging Face),
- fuses modalities using an online-learning fusion model (`SGDClassifier`),
- stores interactions in SQLite and supports immediate online updates via feedback,
- provides an Admin tab to retrain the model from labeled data and download the model.

## Build (CPU)
```bash
# from project root (Dockerfile present)
docker build -t emotion-assistant:latest .
