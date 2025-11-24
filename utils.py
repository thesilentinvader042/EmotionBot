import os
import numpy as np
import soundfile as sf
from pathlib import Path

# transformers imports (lazy-loaded below)
from transformers import AutoFeatureExtractor, AutoModel
import torch

# Environment variable to choose model (default to WavLM base-plus)
AUDIO_EMB_MODEL = os.environ.get("AUDIO_EMB_MODEL", "microsoft/wavlm-base-plus")

# Lazy loader global objects
_feature_extractor = None
_audio_model = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _load_audio_model():
    global _feature_extractor, _audio_model
    if _feature_extractor is None or _audio_model is None:
        _feature_extractor = AutoFeatureExtractor.from_pretrained(AUDIO_EMB_MODEL)
        _audio_model = AutoModel.from_pretrained(AUDIO_EMB_MODEL)
        _audio_model.to(_device)
        _audio_model.eval()
    return _feature_extractor, _audio_model

def load_audio_wave(path, target_sr=None):
    # Use soundfile to read
    y, sr = sf.read(path, dtype='float32')
    # If multi-channel, average to mono
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if target_sr is not None and sr != target_sr:
        # use librosa for resampling (import lazily)
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    return y, sr

def extract_audio_embedding(path, pooling="mean"):
    """
    Returns a 1D numpy embedding vector for the audio file at `path`.
    pooling: 'mean' or 'max' over time axis
    """
    feat_extractor, model = _load_audio_model()
    # load waveform, convert to required sampling rate
    target_sr = feat_extractor.sampling_rate
    waveform, sr = load_audio_wave(path, target_sr=target_sr)
    # feature extractor expects a list of arrays
    inputs = feat_extractor(waveform, sampling_rate=target_sr, return_tensors="pt", padding=True)
    # move to device
    input_values = inputs.get("input_values").to(_device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(_device)
    # forward
    with torch.no_grad():
        out = model(input_values, attention_mask=attention_mask)
        # many models return last_hidden_state
        if hasattr(out, "last_hidden_state"):
            hidden = out.last_hidden_state  # shape (batch=1, frames, dim)
        else:
            # some pretrained wrappers use 'extract_features' or 'hidden_states'
            hidden = out[0]
        # remove batch dim
        hidden = hidden.squeeze(0).cpu().numpy()  # (frames, dim)
    # pool across frames
    if pooling == "mean":
        emb = np.mean(hidden, axis=0)
    elif pooling == "max":
        emb = np.max(hidden, axis=0)
    else:
        emb = np.mean(hidden, axis=0)
    # normalize embedding (optional)
    norm = np.linalg.norm(emb)
    if norm > 0:
        emb = emb / norm
    return emb.astype(np.float32)

def save_embedding(emb: np.ndarray, out_path: str):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, emb)

def load_embedding(path: str):
    return np.load(path)
