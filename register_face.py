"""
register_face.py — Enroll a New Person
========================================
Captures face images from the webcam, generates embeddings (or LBPH
training samples), and adds them to the known-faces database.

Automatically uses whichever backend is available:
  - face_recognition (dlib) → deep embeddings
  - OpenCV LBPH             → histogram-based (zero extra installs)

Usage:
    python register_face.py                    # interactive mode
    python register_face.py --name "Alice"     # skip name prompt
    python register_face.py --name "Alice" --samples 10
"""

import argparse
import os
import time

import cv2
import numpy as np

from detect import get_detector
from recognize import (
    BACKEND, FaceRecognizer, FaceDatabase, KNOWN_FACES_DIR,
    EMBEDDINGS_PATH, build_database_from_images,
)

# Only import LBPH classes if that's the active backend
if BACKEND == "lbph":
    from recognize import LBPHDatabase

# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------
DEFAULT_SAMPLES = 5          # number of face snapshots to capture
CAPTURE_DELAY   = 0.8        # seconds between automatic captures
MIN_FACE_SIZE   = (80, 80)   # ignore tiny detections during enrollment


def register_person(name: str, num_samples: int = DEFAULT_SAMPLES,
                    detector_backend: str = "haar",
                    camera_index: int = 0) -> bool:
    """
    Interactive enrollment flow:
      1. Open the webcam.
      2. Detect the user's face and show a live preview.
      3. Capture *num_samples* images (auto or with spacebar).
      4. Compute embeddings / train LBPH and store in the database.
      5. Save raw images to ``known_faces/images/<name>/``.

    Returns True if at least one sample was successfully saved.
    """
    # ---- Set up detector ----
    detector = get_detector(detector_backend)

    # ---- Set up recognizer (auto-selects backend) ----
    recognizer = FaceRecognizer()

    # Prepare image save directory
    person_img_dir = os.path.join(KNOWN_FACES_DIR, name)
    os.makedirs(person_img_dir, exist_ok=True)

    # ---- Open webcam ----
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return False

    print(f"\n{'=' * 55}")
    print(f"  Enrolling: {name}")
    print(f"  Backend:   {BACKEND}")
    print(f"  Samples:   {num_samples}")
    print(f"{'=' * 55}")
    print("  [SPACE] — capture manually")
    print("  [A]     — toggle auto-capture")
    print("  [Q]     — quit enrollment")
    print(f"{'=' * 55}\n")

    captured = 0
    auto_capture = False
    last_capture_time = 0
    embeddings_saved = 0
    lbph_faces = []   # only used for LBPH backend

    while captured < num_samples:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read from webcam.")
            break

        display = frame.copy()
        faces = detector.detect(frame)

        # Draw all detected faces
        for (x, y, w, h) in faces:
            cv2.rectangle(display, (x, y), (x + w, y + h), (255, 200, 0), 2)

        # Status overlay
        status = f"Captured: {captured}/{num_samples}  |  Auto: {'ON' if auto_capture else 'OFF'}"
        cv2.putText(display, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(display, f"Enrolling: {name}  [{BACKEND}]", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

        if not faces:
            cv2.putText(display, "No face detected - adjust position",
                        (10, display.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255), 2, cv2.LINE_AA)

        cv2.imshow("Register Face", display)

        # ---- Handle key presses ----
        key = cv2.waitKey(1) & 0xFF
        should_capture = False

        if key == ord("q"):
            print("[INFO] Enrollment cancelled by user.")
            break
        elif key == ord("a"):
            auto_capture = not auto_capture
            print(f"[INFO] Auto-capture {'enabled' if auto_capture else 'disabled'}.")
        elif key == ord(" "):
            should_capture = True

        if auto_capture and faces and (time.time() - last_capture_time) >= CAPTURE_DELAY:
            should_capture = True

        # ---- Capture logic ----
        if should_capture and faces:
            largest = max(faces, key=lambda f: f[2] * f[3])
            x, y, w, h = largest

            if w < MIN_FACE_SIZE[0] or h < MIN_FACE_SIZE[1]:
                print(f"  [SKIP] Face too small ({w}x{h}px). Move closer.")
                continue

            if BACKEND == "face_recognition":
                # Generate 128-d embedding
                embedding = recognizer.generate_embedding(
                    frame, face_location=(y, x + w, y + h, x)
                )
                if embedding is not None:
                    recognizer.db.add_embedding(name, embedding)
                    embeddings_saved += 1
                else:
                    print("  [SKIP] Could not compute embedding — try again.")
                    continue
            else:
                # LBPH: extract grayscale face ROI for training
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                face_roi = gray[y:y + h, x:x + w]
                face_roi = cv2.resize(face_roi, (200, 200))
                face_roi = cv2.equalizeHist(face_roi)
                lbph_faces.append(face_roi)
                embeddings_saved += 1

            captured += 1

            # Save raw image
            img_filename = f"{captured:03d}.jpg"
            img_path = os.path.join(person_img_dir, img_filename)
            cv2.imwrite(img_path, frame)

            last_capture_time = time.time()
            print(f"  [OK] Sample {captured}/{num_samples} captured.")

            # Brief green flash
            flash = display.copy()
            cv2.rectangle(flash, (0, 0), (flash.shape[1], flash.shape[0]),
                          (0, 255, 0), 15)
            cv2.imshow("Register Face", flash)
            cv2.waitKey(200)

    cap.release()
    cv2.destroyAllWindows()

    # ---- Save database ----
    if embeddings_saved > 0:
        if BACKEND == "face_recognition":
            recognizer.db.save()
        else:
            # LBPH: train/update the model
            db = recognizer.db
            label_id = db.get_or_create_id(name)
            labels = [label_id] * len(lbph_faces)
            db.update(lbph_faces, labels)
            db.save()

        print(f"\n[SUCCESS] Enrolled '{name}' with {embeddings_saved} sample(s).")
        print(f"          Images saved to: {person_img_dir}")
        return True
    else:
        print(f"\n[WARN] No samples captured for '{name}'.")
        return False


# ========================== CLI Entry Point ================================

def main():
    parser = argparse.ArgumentParser(
        description="Register a new person in the face-recognition database."
    )
    parser.add_argument("--name", type=str, default=None,
                        help="Name of the person to enroll.")
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES,
                        help=f"Number of samples to capture (default: {DEFAULT_SAMPLES}).")
    parser.add_argument("--backend", type=str, default="haar", choices=["haar", "dnn"],
                        help="Face detection backend (default: haar).")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index (default: 0).")
    args = parser.parse_args()

    name = args.name
    if not name:
        name = input("Enter the person's name: ").strip()
    if not name:
        print("[ERROR] Name cannot be empty.")
        return

    register_person(name, num_samples=args.samples,
                    detector_backend=args.backend,
                    camera_index=args.camera)


if __name__ == "__main__":
    main()
