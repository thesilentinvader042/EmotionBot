# Dockerfile (CPU)
FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt /app/requirements.txt

RUN python -m pip install --upgrade pip
# Install CPU PyTorch wheel
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY backend /app

EXPOSE 7860

RUN mkdir -p /app/data /app/models /app/data/audio

ENV WHISPER_MODEL=tiny

CMD ["python", "app_gradio.py"]
