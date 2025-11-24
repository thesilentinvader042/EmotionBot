import os
import joblib
import numpy as np
from pathlib import Path
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
import shutil
import tempfile
import time

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True, parents=True)
FUSION_PATH = MODELS_DIR / "fusion_clf.joblib"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
CHECKPOINT_DIR = MODELS_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True, parents=True)

# checkpoint retention
MAX_CHECKPOINTS = int(os.environ.get("MAX_CHECKPOINTS", "10"))

class FusionModel:
    def __init__(self, feature_dim):
        """
        feature_dim: embedding_dim + 1 (text_mapped)
        """
        self.feature_dim = int(feature_dim)
        self._ensure_model()

    def _atomic_save(self, obj, path: Path):
        # write to temp file then move (atomic)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(delete=False, dir=str(path.parent)) as tmp:
            joblib.dump(obj, tmp.name)
            tmp.flush()
        # move temp to final
        shutil.move(tmp.name, str(path))

    def _ensure_model(self):
        if FUSION_PATH.exists() and SCALER_PATH.exists():
            self.clf = joblib.load(FUSION_PATH)
            self.scaler = joblib.load(SCALER_PATH)
            print("FusionModel: loaded existing model.")
            # validate dims: scaler expects feature_dim
            if getattr(self.scaler, "mean_", None) is not None:
                if self.scaler.mean_.shape[0] != self.feature_dim:
                    print("WARNING: scaler mean shape mismatch; reinitializing scaler to match feature_dim")
                    self._init_from_scratch()
        else:
            self._init_from_scratch()

    def _init_from_scratch(self):
        # initialize scaler and classifier with synthetic seeds to set shapes
        self.clf = SGDClassifier(loss="log_loss", max_iter=5)
        self.scaler = StandardScaler()
        # build synthetic X_init with small variation to set scaler shape
        X_init = np.zeros((3, self.feature_dim))
        X_init[0, :] = 0.01
        X_init[1, :] = 0.05
        X_init[2, :] = 0.1
        y_init = np.array([0,1,2])
        self.scaler.fit(X_init)
        Xs = self.scaler.transform(X_init)
        self.clf.partial_fit(Xs, y_init, classes=np.array([0,1,2]))
        self.save()
        print("FusionModel: initialized new model with synthetic seeds.")

    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != self.feature_dim:
            raise ValueError(f"Expected feature dim {self.feature_dim}, got {X.shape[1]}")
        Xs = self.scaler.transform(X)
        probs = self.clf.predict_proba(Xs)
        idx = int(np.argmax(probs, axis=1)[0])
        return idx, float(probs[0, idx]), probs[0]

    def partial_fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        if X.ndim == 1:
            X = X.reshape(1, -1)
            y = y.reshape(1,)
        # try transform; if fails, fit scaler on combined zeros + X
        try:
            Xs = self.scaler.transform(X)
        except Exception:
            self.scaler.fit(np.vstack([np.zeros((1, self.feature_dim)), X]))
            Xs = self.scaler.transform(X)
        self.clf.partial_fit(Xs, y)
        self.save(checkpoint=True)

    def save(self, checkpoint=False):
        # atomic save canonical
        self._atomic_save(self.clf, FUSION_PATH)
        self._atomic_save(self.scaler, SCALER_PATH)
        if checkpoint:
            self._save_checkpoint()

    def _save_checkpoint(self):
        ts = time.strftime("%Y%m%d_%H%M%S")
        cp_clf = CHECKPOINT_DIR / f"fusion_clf_{ts}.joblib"
        cp_scaler = CHECKPOINT_DIR / f"scaler_{ts}.joblib"
        joblib.dump(self.clf, cp_clf)
        joblib.dump(self.scaler, cp_scaler)
        # enforce retention
        self._rotate_checkpoints()

    def _rotate_checkpoints(self):
        # list checkpoint files for classifier (sorted by mtime)
        files = sorted(CHECKPOINT_DIR.glob("fusion_clf_*.joblib"), key=lambda p: p.stat().st_mtime)
        if len(files) > MAX_CHECKPOINTS:
            to_delete = files[:len(files)-MAX_CHECKPOINTS]
            for f in to_delete:
                try:
                    f.unlink()
                except Exception:
                    pass
            # also cleanup corresponding scaler files (best-effort)
            scaler_files = sorted(CHECKPOINT_DIR.glob("scaler_*.joblib"), key=lambda p: p.stat().st_mtime)
            if len(scaler_files) > MAX_CHECKPOINTS:
                for f in scaler_files[:len(scaler_files)-MAX_CHECKPOINTS]:
                    try:
                        f.unlink()
                    except Exception:
                        pass

    def list_checkpoints(self):
        return sorted(CHECKPOINT_DIR.glob("fusion_clf_*.joblib"), key=lambda p: p.stat().st_mtime)

    def restore_checkpoint(self, checkpoint_path: Path):
        """
        Restore a named checkpoint (both clf and scaler must be present with matching timestamp)
        checkpoint_path: path to fusion_clf_YYYYmmdd_HHMMSS.joblib
        """
        cpname = checkpoint_path.name
        # find timestamp
        ts = cpname.replace("fusion_clf_", "").replace(".joblib", "")
        scaler_cp = CHECKPOINT_DIR / f"scaler_{ts}.joblib"
        if not checkpoint_path.exists() or not scaler_cp.exists():
            raise FileNotFoundError("Checkpoint files not found")
        clf = joblib.load(checkpoint_path)
        scaler = joblib.load(scaler_cp)
        # atomic move to canonical
        self._atomic_save(clf, FUSION_PATH)
        self._atomic_save(scaler, SCALER_PATH)
        # reload in memory
        self.clf = clf
        self.scaler = scaler
