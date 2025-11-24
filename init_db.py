from db import init_db
from pathlib import Path

Path("data").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

init_db()
print("DB initialized.")