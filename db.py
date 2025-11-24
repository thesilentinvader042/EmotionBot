import sqlite3
from pathlib import Path

DB_PATH = Path("data") / "interactions.db"

def init_db():
    DB_PATH.parent.mkdir(exist_ok=True, parents=True)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # Note: store embedding_path (path to .npy embedding file) instead of CSV features
    cur.execute("""
    CREATE TABLE IF NOT EXISTS interactions (
      id TEXT PRIMARY KEY,
      audio_path TEXT,
      transcript TEXT,
      embedding_path TEXT,
      text_sentiment_label TEXT,
      fused_label TEXT,
      user_label TEXT,
      created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)
    conn.commit()
    conn.close()
