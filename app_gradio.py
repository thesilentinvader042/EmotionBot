# backend/app_gradio.py
import os
import uuid
import sqlite3
import threading
from pathlib import Path
import gradio as gr
import whisper
from transformers import pipeline
import numpy as np
import joblib
from db import init_db, DB_PATH
from utils import extract_audio_embedding, save_embedding, load_embedding
from model_manager import FusionModel, CHECKPOINT_DIR

# Ensure data folders and DB
Path("data").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)
Path("data/audio").mkdir(exist_ok=True)
Path("data/embeddings").mkdir(exist_ok=True)
init_db()

# Audio embedding model (env var)
AUDIO_EMB_MODEL = os.environ.get("AUDIO_EMB_MODEL", "microsoft/wavlm-base-plus")
print("Audio embedding model:", AUDIO_EMB_MODEL)

# Load Whisper (env WHISPER_MODEL)
WHISPER_MODEL_NAME = os.environ.get("WHISPER_MODEL", "tiny")
print(f"Loading Whisper model {WHISPER_MODEL_NAME}...")
whisper_model = whisper.load_model(WHISPER_MODEL_NAME)

print("Loading sentiment pipeline...")
sentiment_pipe = pipeline("sentiment-analysis")

# Determine embedding dim by running a quick sample on 0s if needed.
# We'll lazily initialize FusionModel after determining embedding_dim
def get_embedding_dim_sample():
    # create a 0.5s silent array at model sampling rate
    from utils import _load_audio_model
    feat_extractor, model = _load_audio_model()  # this will load the audio model and set device
    sr = feat_extractor.sampling_rate
    # generate 0.5s of silence
    import numpy as np
    silence = np.zeros(int(0.5 * sr), dtype=np.float32)
    # use feature extractor to create inputs and compute embedding quickly
    emb = extract_audio_embedding_from_array(silence, sr, pooling="mean")
    return emb.shape[0]

# helper to extract emb from numpy array (internal)
def extract_audio_embedding_from_array(waveform, sr, pooling="mean"):
    # this function mirrors utils.extract_audio_embedding but works with an in-memory array
    from utils import _load_audio_model, np
    feat_extractor, model = _load_audio_model()
    inputs = feat_extractor(waveform, sampling_rate=sr, return_tensors="pt", padding=True)
    input_values = inputs.get("input_values").to(model.device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(model.device)
    import torch
    with torch.no_grad():
        out = model(input_values, attention_mask=attention_mask)
        if hasattr(out, "last_hidden_state"):
            hidden = out.last_hidden_state.squeeze(0).cpu().numpy()
        else:
            hidden = out[0].squeeze(0).cpu().numpy()
    if pooling == "mean":
        emb = np.mean(hidden, axis=0)
    else:
        emb = np.mean(hidden, axis=0)
    emb = emb / (np.linalg.norm(emb) + 1e-12)
    return emb.astype(np.float32)

# Determine embedding dim by running a small probe (lazy)
try:
    # Try to probe embedding dim (this will load the audio model)
    from utils import _load_audio_model
    feat_extractor, model = _load_audio_model()
    embedding_dim = model.config.hidden_size if hasattr(model.config, "hidden_size") else None
    if embedding_dim is None:
        # fallback: compute via a small silence array
        embedding_dim = extract_audio_embedding_from_array(np.zeros(int(0.3 * feat_extractor.sampling_rate), dtype=np.float32), feat_extractor.sampling_rate).shape[0]
except Exception as e:
    print("Warning: could not probe embedding dim directly, will set conservative default 768.", e)
    embedding_dim = 768

# Final feature dim = embedding_dim + 1 (text_mapped)
FEATURE_DIM = int(embedding_dim) + 1
print("Embedding dim:", embedding_dim, "Final feature dim:", FEATURE_DIM)

# Initialize fusion model with correct feature dim
fusion_model = FusionModel(feature_dim=FEATURE_DIM)
LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}

# helper to save audio file and get path (same as before)
def save_uploaded_audio(audio_path_or_bytes):
    """
    Accepts:
      - None -> returns None
      - a filepath string (temp path from gradio) -> copies and returns new path
      - bytes-like -> writes bytes to a new file and returns path
    """
    if audio_path_or_bytes is None:
        return None

    # If it's already a path string
    if isinstance(audio_path_or_bytes, str) and Path(audio_path_or_bytes).exists():
        src = Path(audio_path_or_bytes)
        ext = src.suffix or ".wav"
        dst = Path("data") / "audio" / f"{uuid.uuid4().hex}{ext}"
        dst.parent.mkdir(exist_ok=True, parents=True)
        with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
            fdst.write(fsrc.read())
        return str(dst)

    # If bytes-like (uploaded file content)
    try:
        # some gradio versions provide a tuple (sampling_rate, np_array) — handle that too
        if isinstance(audio_path_or_bytes, tuple) and len(audio_path_or_bytes) >= 2:
            import soundfile as sf, numpy as np, tempfile
            arr, sr = audio_path_or_bytes[0], audio_path_or_bytes[1]
            dst = Path("data") / "audio" / f"{uuid.uuid4().hex}.wav"
            dst.parent.mkdir(exist_ok=True, parents=True)
            sf.write(str(dst), np.array(arr), int(sr))
            return str(dst)

        # bytes-like
        if isinstance(audio_path_or_bytes, (bytes, bytearray)):
            dst = Path("data") / "audio" / f"{uuid.uuid4().hex}.wav"
            dst.parent.mkdir(exist_ok=True, parents=True)
            with open(dst, "wb") as f:
                f.write(audio_path_or_bytes)
            return str(dst)
    except Exception:
        pass

    # fallback: not a recognized type
    return None


def analyze_audio_gr(audio_file):
    # early validation
    if audio_file is None:
        return "No audio received. Please record or upload an audio clip and then click Analyze.", {}

    audio_path = save_uploaded_audio(audio_file)
    if audio_path is None:
        return "Failed to read the provided audio. Please try uploading a WAV/MP3 or re-record.", {}

    # Transcribe
    whisper_res = whisper_model.transcribe(audio_path)
    transcript = whisper_res.get("text", "").strip()

    # Text sentiment
    if transcript:
        t = sentiment_pipe(transcript[:1000])[0]
        text_label = t["label"].lower()
        text_score = float(t["score"])
        text_mapped = 2 if text_label.startswith("pos") else 0
    else:
        text_label = "neutral"
        text_score = 0.5
        text_mapped = 1

    # Audio embedding
    emb = extract_audio_embedding(audio_path, pooling="mean")  # returns 1D numpy
    # Save embedding to file
    interaction_id = uuid.uuid4().hex
    emb_path = Path("data") / "embeddings" / f"{interaction_id}.npy"
    save_embedding(emb, str(emb_path))

    # Prepare feature vector for fusion: [embedding..., text_mapped]
    X = np.concatenate([emb, [text_mapped]])

    # Simple audio heuristic (optional)
    # For heuristic we can check energy roughly (use soundfile read)
    try:
        import soundfile as sf
        y, sr = sf.read(audio_path, dtype='float32')
        if y.ndim > 1:
            y = y.mean(axis=1)
        rms = float(np.sqrt((y**2).mean())) if y.size>0 else 0.0
    except Exception:
        rms = 0.0
    audio_est = "neutral/calm"
    if rms > 0.03:
        audio_est = "angry/excited"
    elif rms < 0.005:
        audio_est = "sad/low-energy"

    # Fusion prediction
    idx, conf, proba_vec = fusion_model.predict(X)
    fused_label = LABEL_MAP.get(idx, "neutral")
    fused_conf = conf

    # Assistant reply
    if fused_label == "negative":
        reply = f"I'm sorry you're feeling down. I heard: \"{transcript}\". Want to tell me more?"
    elif fused_label == "positive":
        reply = f"You sound upbeat! I heard: \"{transcript}\". Tell me more if you want."
    else:
        reply = f"I hear a calm/neutral tone. You said: \"{transcript}\"."

    # store to DB (embedding_path stored)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO interactions (id, audio_path, transcript, embedding_path, text_sentiment_label, fused_label, user_label) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (interaction_id, audio_path, transcript, str(emb_path), text_label, fused_label, None)
    )
    conn.commit()
    conn.close()

    display = f"Transcript: {transcript}\n\nText sentiment: {text_label} (score={round(text_score,3)})\nAudio (heuristic): {audio_est}\nFused: {fused_label} (conf={round(fused_conf,3)})\n\nAssistant: {reply}\n\nInteraction ID: {interaction_id}"
    details = {
        "transcript": transcript,
        "text_sentiment_label": text_label,
        "text_sentiment_score": text_score,
        "audio_emotion_estimate": audio_est,
        "fused_label": fused_label,
        "fused_confidence": fused_conf,
        "assistant_reply": reply,
        "interaction_id": interaction_id,
        "embedding_path": str(emb_path)
    }
    return display, details

def feedback_gr(interaction_id, correct_label):
    if correct_label not in {"positive", "neutral", "negative"}:
        return {"status": "error", "detail": "label must be one of positive|neutral|negative"}

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT embedding_path, text_sentiment_label FROM interactions WHERE id=?", (interaction_id,))
    row = cur.fetchone()
    if not row:
        conn.close()
        return {"status": "error", "detail": "interaction not found"}
    embedding_path, text_label = row
    conn.close()
    # load embedding
    emb = load_embedding(embedding_path)
    text_mapped = 2 if text_label and text_label.startswith("pos") else 0
    X = np.concatenate([emb, [text_mapped]])
    label_map = {"negative":0, "neutral":1, "positive":2}
    y = np.array([label_map[correct_label]])

    # online update (partial_fit)
    fusion_model.partial_fit(X, y)

    # update DB
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("UPDATE interactions SET user_label=? WHERE id=?", (correct_label, interaction_id))
    conn.commit()
    conn.close()

    return {"status": "ok", "message": "feedback recorded and model updated"}

# Admin functions: retrain, list checkpoints, restore checkpoint
def get_labeled_count():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM interactions WHERE user_label IS NOT NULL")
    cnt = cur.fetchone()[0]
    conn.close()
    return int(cnt)

def retrain_batch():
    def do_retrain():
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT embedding_path, text_sentiment_label, user_label FROM interactions WHERE user_label IS NOT NULL")
        rows = cur.fetchall()
        conn.close()
        if not rows:
            return {"status": "error", "detail": "no labeled data"}
        Xs = []
        ys = []
        label_map = {"negative":0, "neutral":1, "positive":2}
        for emb_path, text_label, user_label in rows:
            emb = load_embedding(emb_path)
            text_mapped = 2 if text_label and text_label.startswith("pos") else 0
            Xs.append(np.concatenate([emb, [text_mapped]]))
            ys.append(label_map[user_label])
        Xs = np.vstack(Xs)
        ys = np.array(ys)
        fusion_model.retrain_from_dataset(Xs, ys)
    thread = threading.Thread(target=do_retrain, daemon=True)
    thread.start()
    return {"status":"started", "message":"retraining in background"}

def list_checkpoints():
    cps = sorted(CHECKPOINT_DIR.glob("fusion_clf_*.joblib"), key=lambda p: p.stat().st_mtime)
    return [str(p) for p in cps]

def restore_checkpoint(path_str):
    p = Path(path_str)
    if not p.exists():
        return {"status":"error","detail":"checkpoint not found"}
    try:
        fusion_model.restore_checkpoint(p)
        return {"status":"ok","message":"restored checkpoint"}
    except Exception as e:
        return {"status":"error","detail":str(e)}

# Gradio UI (similar layout with added admin controls for listing/restoring checkpoints)
with gr.Blocks(title="Emotion-aware Voice Assistant (WavLM embeddings)") as demo:
    gr.Markdown("# Emotion-aware Voice Assistant (Embeddings + Checkpointing)")
    with gr.Tab("User"):
        with gr.Row():
            with gr.Column(scale=1):
                audio_in = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Record or upload audio")
                analyze_btn = gr.Button("Analyze")
                interaction_id_box = gr.Textbox(label="Interaction ID (for feedback)", interactive=True)
                with gr.Row():
                    pos_btn = gr.Button("Mark Positive")
                    neu_btn = gr.Button("Mark Neutral")
                    neg_btn = gr.Button("Mark Negative")
            with gr.Column(scale=1):
                out_text = gr.Textbox(label="Result summary", lines=12)
                out_json = gr.JSON(label="Details")
        analyze_btn.click(fn=analyze_audio_gr, inputs=[audio_in], outputs=[out_text, out_json])
        pos_btn.click(fn=lambda iid: feedback_gr(iid, "positive"), inputs=[interaction_id_box], outputs=[gr.JSON()])
        neu_btn.click(fn=lambda iid: feedback_gr(iid, "neutral"), inputs=[interaction_id_box], outputs=[gr.JSON()])
        neg_btn.click(fn=lambda iid: feedback_gr(iid, "negative"), inputs=[interaction_id_box], outputs=[gr.JSON()])

    with gr.Tab("Admin"):
        lbl_count = gr.Label(value=f"Labeled samples: {get_labeled_count()}")
        retrain_btn = gr.Button("Retrain model from labeled data (batch)")
        retrain_status = gr.Textbox(label="Retrain status", lines=3)
        checkpoint_list = gr.Dropdown(choices=list_checkpoints(), label="Available checkpoints", interactive=True)
        restore_btn = gr.Button("Restore selected checkpoint")
        restore_status = gr.Textbox(label="Restore status", lines=3)
        refresh_btn = gr.Button("Refresh checkpoints & stats")
        refresh_output = gr.JSON(label="Checkpoints")

        retrain_btn.click(fn=lambda: retrain_batch(), inputs=[], outputs=[retrain_status, lbl_count])
        refresh_btn.click(fn=lambda: (get_labeled_count(), list_checkpoints()), inputs=[], outputs=[lbl_count, refresh_output])
        restore_btn.click(fn=lambda cp: restore_checkpoint(cp), inputs=[checkpoint_list], outputs=[restore_status])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
