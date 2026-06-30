"""
recognize.py — Face Recognition Module
========================================
Provides two recognition backends:

  1. **face_recognition** (dlib-based) — 128-d deep embeddings, very accurate.
     Requires: ``pip install face_recognition`` (needs dlib + C++ build tools).

  2. **OpenCV LBPH** — Local Binary Pattern Histograms, built into OpenCV.
     Works out-of-the-box with zero extra installs. Less accurate but
     perfectly functional for demos and moderate use.

The module auto-detects which backend is available and falls back
gracefully.

Database layout (``known_faces/`` directory)::

    known_faces/
    ├── embeddings.pkl          ← deep-embedding DB  (face_recognition)
    ├── lbph_model.yml          ← LBPH trained model (OpenCV fallback)
    ├── lbph_labels.pkl         ← label map for LBPH
    └── images/
        ├── Alice/
        │   ├── 01.jpg
        │   └── 02.jpg
        └── Bob/
            └── 01.jpg
"""

import os
import pickle
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Try importing face_recognition; fall back to OpenCV LBPH if unavailable
# ---------------------------------------------------------------------------
try:
    import face_recognition
    BACKEND = "face_recognition"
except ImportError:
    face_recognition = None
    BACKEND = "lbph"

print(f"[INFO] Recognition backend: {BACKEND}")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWN_FACES_DIR = os.path.join(_DIR, "known_faces", "images")
EMBEDDINGS_PATH = os.path.join(_DIR, "known_faces", "embeddings.pkl")
LBPH_MODEL_PATH = os.path.join(_DIR, "known_faces", "lbph_model.yml")
LBPH_LABELS_PATH = os.path.join(_DIR, "known_faces", "lbph_labels.pkl")


# ╔═════════════════════════════════════════════════════════════════════════╗
# ║                    BACKEND 1: face_recognition (dlib)                  ║
# ╚═════════════════════════════════════════════════════════════════════════╝

class FaceDatabase:
    """
    Stores and retrieves 128-d face embeddings keyed by person name.
    The database is persisted as a pickle file.
    """

    def __init__(self, embeddings_path: str = EMBEDDINGS_PATH):
        self.path = embeddings_path
        self.data: Dict[str, List[np.ndarray]] = {}
        self._load()

    def _load(self):
        if os.path.isfile(self.path):
            with open(self.path, "rb") as f:
                self.data = pickle.load(f)
            print(f"[INFO] Loaded {len(self.data)} person(s) from embedding database.")
        else:
            self.data = {}

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "wb") as f:
            pickle.dump(self.data, f)
        print(f"[INFO] Embedding database saved ({len(self.data)} person(s)).")

    def add_embedding(self, name: str, embedding: np.ndarray):
        self.data.setdefault(name, []).append(embedding)

    def remove_person(self, name: str) -> bool:
        return self.data.pop(name, None) is not None

    def list_people(self) -> List[str]:
        return sorted(self.data.keys())

    @property
    def all_embeddings(self) -> Tuple[List[str], List[np.ndarray]]:
        names, embeddings = [], []
        for name, embs in self.data.items():
            for emb in embs:
                names.append(name)
                embeddings.append(emb)
        return names, embeddings


class DlibFaceRecognizer:
    """
    Recognition using dlib's 128-d deep face embeddings
    (via the ``face_recognition`` library).
    """

    def __init__(self, database: FaceDatabase, tolerance: float = 0.5,
                 model: str = "small"):
        if face_recognition is None:
            raise ImportError("face_recognition library is not installed.")
        self.db = database
        self.tolerance = tolerance
        self.model = model

    def generate_embedding(self, frame: np.ndarray,
                           face_location: Optional[tuple] = None) -> Optional[np.ndarray]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if face_location is not None:
            locations = [face_location]
        else:
            locations = face_recognition.face_locations(rgb, model="hog")
            if not locations:
                return None
        encodings = face_recognition.face_encodings(
            rgb, known_face_locations=locations, model=self.model
        )
        return encodings[0] if encodings else None

    def identify_faces(self, frame: np.ndarray,
                       face_boxes: list) -> List[Tuple[Tuple, str, float]]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Convert (x, y, w, h) → (top, right, bottom, left)
        fr_locations = [(y, x + w, y + h, x) for (x, y, w, h) in face_boxes]

        encodings = face_recognition.face_encodings(
            rgb, known_face_locations=fr_locations, model=self.model
        )

        known_names, known_encodings = self.db.all_embeddings

        results = []
        for box, encoding in zip(face_boxes, encodings):
            name = "Unknown"
            best_distance = float("inf")

            if known_encodings:
                distances = face_recognition.face_distance(known_encodings, encoding)
                min_idx = int(np.argmin(distances))
                best_distance = distances[min_idx]
                if best_distance <= self.tolerance:
                    name = known_names[min_idx]

            results.append((box, name, best_distance))
        return results


# ╔═════════════════════════════════════════════════════════════════════════╗
# ║                    BACKEND 2: OpenCV LBPH (fallback)                   ║
# ╚═════════════════════════════════════════════════════════════════════════╝

class LBPHDatabase:
    """
    Manages the LBPH face recognizer model and label mapping.
    Uses OpenCV's built-in LBPH recognizer — no extra installs needed.
    """

    def __init__(self, model_path: str = LBPH_MODEL_PATH,
                 labels_path: str = LBPH_LABELS_PATH):
        self.model_path = model_path
        self.labels_path = labels_path
        self.recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=2, neighbors=8, grid_x=8, grid_y=8
        )
        self.label_map: Dict[int, str] = {}   # id → name
        self.name_map: Dict[str, int] = {}    # name → id
        self._trained = False
        self._load()

    def _load(self):
        if os.path.isfile(self.model_path) and os.path.isfile(self.labels_path):
            self.recognizer.read(self.model_path)
            with open(self.labels_path, "rb") as f:
                self.label_map = pickle.load(f)
            self.name_map = {v: k for k, v in self.label_map.items()}
            self._trained = True
            print(f"[INFO] Loaded LBPH model with {len(self.label_map)} person(s).")
        else:
            print("[INFO] No LBPH model found — will train on first use.")

    def save(self):
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        self.recognizer.write(self.model_path)
        with open(self.labels_path, "wb") as f:
            pickle.dump(self.label_map, f)
        print(f"[INFO] LBPH model saved ({len(self.label_map)} person(s)).")

    @property
    def is_trained(self) -> bool:
        return self._trained

    def list_people(self) -> List[str]:
        return sorted(self.label_map.values())

    def train(self, faces: List[np.ndarray], labels: List[int]):
        """Train the LBPH recognizer on grayscale face images + int labels."""
        self.recognizer.train(faces, np.array(labels))
        self._trained = True

    def update(self, faces: List[np.ndarray], labels: List[int]):
        """Update (incremental training) the LBPH recognizer."""
        if self._trained:
            self.recognizer.update(faces, np.array(labels))
        else:
            self.train(faces, labels)

    def predict(self, face_gray: np.ndarray) -> Tuple[int, float]:
        """Predict label and confidence for a grayscale face ROI."""
        if not self._trained:
            return -1, float("inf")
        label, confidence = self.recognizer.predict(face_gray)
        return label, confidence

    def get_or_create_id(self, name: str) -> int:
        """Return the integer ID for a name, creating one if new."""
        if name in self.name_map:
            return self.name_map[name]
        new_id = max(self.label_map.keys(), default=-1) + 1
        self.label_map[new_id] = name
        self.name_map[name] = new_id
        return new_id


class LBPHFaceRecognizer:
    """
    Face recognition using OpenCV's LBPH algorithm.
    Works out-of-the-box — no dlib/face_recognition needed.
    """

    def __init__(self, database: LBPHDatabase, confidence_threshold: float = 70.0):
        """
        Parameters
        ----------
        confidence_threshold : float
            LBPH confidence threshold. *Lower* = more confident match.
            Faces above this threshold are labelled "Unknown".
            Typical range: 50 (strict) to 100 (lenient).
        """
        self.db = database
        self.confidence_threshold = confidence_threshold
        self._face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def _extract_face_roi(self, frame: np.ndarray,
                          box: Tuple[int, int, int, int],
                          target_size: Tuple[int, int] = (200, 200)) -> np.ndarray:
        """Extract and resize a grayscale face ROI from frame."""
        x, y, w, h = box
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_roi = gray[y:y + h, x:x + w]
        face_roi = cv2.resize(face_roi, target_size)
        # Histogram equalisation for lighting invariance
        face_roi = cv2.equalizeHist(face_roi)
        return face_roi

    def generate_embedding(self, frame: np.ndarray,
                           face_location: Optional[tuple] = None) -> Optional[np.ndarray]:
        """
        For LBPH, the "embedding" is the preprocessed grayscale face ROI.
        Kept for API compatibility with DlibFaceRecognizer.
        """
        if face_location is not None:
            # face_location comes as (top, right, bottom, left)
            top, right, bottom, left = face_location
            box = (left, top, right - left, bottom - top)
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self._face_cascade.detectMultiScale(gray, 1.1, 5)
            if len(faces) == 0:
                return None
            # Pick the largest face
            box = max(faces, key=lambda f: f[2] * f[3])
            box = tuple(box)

        return self._extract_face_roi(frame, box)

    def identify_faces(self, frame: np.ndarray,
                       face_boxes: list) -> List[Tuple[Tuple, str, float]]:
        results = []
        for box in face_boxes:
            face_roi = self._extract_face_roi(frame, box)
            label_id, confidence = self.db.predict(face_roi)

            # LBPH: lower confidence = better match
            if label_id >= 0 and confidence <= self.confidence_threshold:
                name = self.db.label_map.get(label_id, "Unknown")
            else:
                name = "Unknown"

            results.append((box, name, confidence))
        return results


# ╔═════════════════════════════════════════════════════════════════════════╗
# ║                     Unified Interface (factory)                        ║
# ╚═════════════════════════════════════════════════════════════════════════╝

class FaceRecognizer:
    """
    Unified wrapper that automatically selects the best available backend.

    - If ``face_recognition`` is installed → uses 128-d deep embeddings.
    - Otherwise → uses OpenCV LBPH (no extra installs).

    The public API is identical regardless of backend.
    """

    def __init__(self, database=None, tolerance: float = 0.5,
                 lbph_threshold: float = 70.0, model: str = "small"):
        self.backend_name = BACKEND

        if BACKEND == "face_recognition":
            if database is None:
                database = FaceDatabase()
            self._db = database
            self._engine = DlibFaceRecognizer(database, tolerance, model)
        else:
            if database is None:
                database = LBPHDatabase()
            self._db = database
            self._engine = LBPHFaceRecognizer(database, lbph_threshold)

    @property
    def db(self):
        return self._db

    def generate_embedding(self, frame, face_location=None):
        return self._engine.generate_embedding(frame, face_location)

    def identify_faces(self, frame, face_boxes):
        return self._engine.identify_faces(frame, face_boxes)


# ======================== Drawing Utilities ================================

def draw_recognition_results(frame: np.ndarray, results: list,
                             show_distance: bool = False) -> np.ndarray:
    """
    Draw labelled bounding boxes on *frame* (in-place).

    Color coding: green = known, red = unknown.
    """
    for (x, y, w, h), name, dist in results:
        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

        # Bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        # Label
        label = name
        if show_distance and dist != float("inf"):
            label += f" ({dist:.1f})"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)

        cv2.rectangle(frame, (x, y - th - 10), (x + tw + 6, y), color, cv2.FILLED)
        cv2.putText(frame, label, (x + 3, y - 6), font, font_scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)

    return frame


# =================== Build database from images ===========================

def build_database_from_images(images_dir: str = KNOWN_FACES_DIR) -> object:
    """
    Scan ``images_dir`` for sub-folders (one per person), build the
    appropriate database for the active backend, and save.

    Returns the database object (FaceDatabase or LBPHDatabase).
    """
    if not os.path.isdir(images_dir):
        print(f"[WARN] Images directory not found: {images_dir}")
        if BACKEND == "face_recognition":
            return FaceDatabase()
        else:
            return LBPHDatabase()

    if BACKEND == "face_recognition":
        return _build_dlib_database(images_dir)
    else:
        return _build_lbph_database(images_dir)


def _build_dlib_database(images_dir: str) -> FaceDatabase:
    """Build embedding database using face_recognition."""
    db = FaceDatabase()
    db.data.clear()
    recognizer = DlibFaceRecognizer(db)

    for person_name in sorted(os.listdir(images_dir)):
        person_dir = os.path.join(images_dir, person_name)
        if not os.path.isdir(person_dir):
            continue

        print(f"[INFO] Encoding faces for '{person_name}' ...")
        for img_file in sorted(os.listdir(person_dir)):
            img_path = os.path.join(person_dir, img_file)
            frame = cv2.imread(img_path)
            if frame is None:
                continue

            embedding = recognizer.generate_embedding(frame)
            if embedding is not None:
                db.add_embedding(person_name, embedding)
                print(f"  [OK]   {img_file}")
            else:
                print(f"  [SKIP] No face in {img_file}")

    db.save()
    return db


def _build_lbph_database(images_dir: str) -> LBPHDatabase:
    """Build LBPH model from face images."""
    db = LBPHDatabase()
    db.label_map.clear()
    db.name_map.clear()

    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    all_faces = []
    all_labels = []

    for person_name in sorted(os.listdir(images_dir)):
        person_dir = os.path.join(images_dir, person_name)
        if not os.path.isdir(person_dir):
            continue

        label_id = db.get_or_create_id(person_name)
        print(f"[INFO] Processing faces for '{person_name}' (id={label_id}) ...")

        for img_file in sorted(os.listdir(person_dir)):
            img_path = os.path.join(person_dir, img_file)
            frame = cv2.imread(img_path)
            if frame is None:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

            if len(faces) == 0:
                print(f"  [SKIP] No face in {img_file}")
                continue

            # Use the largest detected face
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            face_roi = gray[y:y + h, x:x + w]
            face_roi = cv2.resize(face_roi, (200, 200))
            face_roi = cv2.equalizeHist(face_roi)

            all_faces.append(face_roi)
            all_labels.append(label_id)
            print(f"  [OK]   {img_file}")

    if all_faces:
        db.train(all_faces, all_labels)
        db.save()
        print(f"[INFO] LBPH model trained with {len(all_faces)} samples, "
              f"{len(db.label_map)} person(s).")
    else:
        print("[WARN] No face images found to train on.")

    return db


# ======================== Standalone entry point ===========================

if __name__ == "__main__":
    print(f"\nActive backend: {BACKEND}")
    print("Building / rebuilding face database from known_faces/images/ ...\n")
    db = build_database_from_images()

    if BACKEND == "face_recognition":
        people = db.list_people()
    else:
        people = db.list_people()

    if people:
        print(f"\nEnrolled people: {', '.join(people)}")
    else:
        print("\nNo people enrolled yet.  Use register_face.py to add someone.")
