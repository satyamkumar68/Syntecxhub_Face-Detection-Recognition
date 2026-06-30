"""
main.py — Real-Time Face Detection & Recognition Pipeline
===========================================================
Combines detection (``detect.py``) and recognition (``recognize.py``)
into a live webcam feed that:

  1. Detects faces every frame.
  2. Identifies each face against the known-faces database.
  3. Draws labelled bounding boxes (green = known, red = unknown).

Auto-selects the best recognition backend:
  - face_recognition (dlib)  → if installed
  - OpenCV LBPH              → fallback (no extra installs)

Usage:
    python main.py                        # defaults (haar, webcam 0)
    python main.py --backend dnn          # use DNN detector
    python main.py --tolerance 0.45       # stricter matching (dlib)
    python main.py --lbph-threshold 60    # stricter matching (LBPH)
    python main.py --source video.mp4     # process a video file
"""

import argparse
import time

import cv2
import numpy as np

from detect import get_detector
from recognize import (
    BACKEND, FaceRecognizer, draw_recognition_results,
    build_database_from_images,
)


def run_pipeline(detector_backend: str = "haar",
                 tolerance: float = 0.5,
                 lbph_threshold: float = 70.0,
                 source=0,
                 show_fps: bool = True,
                 show_distance: bool = False):
    """
    Main loop: capture → detect → recognise → draw → display.
    """
    # ---- Initialise ----
    print(f"[INFO] Recognition backend: {BACKEND}")
    print("[INFO] Initialising face detector ...")
    detector = get_detector(detector_backend)

    print("[INFO] Loading face database ...")
    recognizer = FaceRecognizer(tolerance=tolerance, lbph_threshold=lbph_threshold)

    db = recognizer.db
    people = db.list_people()
    if people:
        print(f"[INFO] Known people: {', '.join(people)}")
    else:
        print("[INFO] Database empty — all faces will be labelled 'Unknown'.")
        print("       Run  python register_face.py  to enroll someone.\n")

    # ---- Open video source ----
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {source}")
        return

    print(f"[INFO] Pipeline running  |  detector={detector_backend}  "
          f"|  recognition={BACKEND}")
    print("[INFO] Press 'q' to quit  |  'r' to rebuild database  "
          "|  'd' to toggle distance\n")

    fps = 0
    frame_count = 0
    fps_start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of video stream.")
            break

        # -- Step 1: Detect --
        faces = detector.detect(frame)

        # -- Step 2: Recognise --
        results = recognizer.identify_faces(frame, faces) if faces else []

        # -- Step 3: Draw --
        draw_recognition_results(frame, results, show_distance=show_distance)

        # -- FPS counter --
        frame_count += 1
        elapsed = time.time() - fps_start
        if elapsed >= 1.0:
            fps = frame_count / elapsed
            frame_count = 0
            fps_start = time.time()

        if show_fps:
            cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1] - 150, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
                        cv2.LINE_AA)

        # -- Face count overlay --
        n = len(results)
        known = sum(1 for _, name, _ in results if name != "Unknown")
        info = f"Faces: {n}  |  Known: {known}  |  Unknown: {n - known}"
        cv2.putText(frame, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)

        # -- Backend label --
        cv2.putText(frame, f"Backend: {BACKEND}", (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)

        cv2.imshow("Face Detection & Recognition", frame)

        # -- Key handling --
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("d"):
            show_distance = not show_distance
            print(f"[INFO] Distance display: {'ON' if show_distance else 'OFF'}")
        elif key == ord("r"):
            print("[INFO] Rebuilding database ...")
            db = build_database_from_images()
            recognizer = FaceRecognizer(
                database=db, tolerance=tolerance, lbph_threshold=lbph_threshold
            )
            print("[INFO] Database rebuilt.\n")

    cap.release()
    cv2.destroyAllWindows()


# ========================== CLI Entry Point ================================

def main():
    parser = argparse.ArgumentParser(
        description="Real-time face detection & recognition pipeline."
    )
    parser.add_argument("--backend", default="haar", choices=["haar", "dnn"],
                        help="Detection backend (default: haar).")
    parser.add_argument("--tolerance", type=float, default=0.5,
                        help="Dlib recognition tolerance — lower = stricter (default: 0.5).")
    parser.add_argument("--lbph-threshold", type=float, default=70.0,
                        help="LBPH confidence threshold — lower = stricter (default: 70.0).")
    parser.add_argument("--source", default="0",
                        help="Video source — 0 for webcam, or path to video.")
    parser.add_argument("--no-fps", action="store_true",
                        help="Hide FPS counter.")
    parser.add_argument("--show-distance", action="store_true",
                        help="Show confidence/distance alongside names.")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source

    run_pipeline(
        detector_backend=args.backend,
        tolerance=args.tolerance,
        lbph_threshold=args.lbph_threshold,
        source=source,
        show_fps=not args.no_fps,
        show_distance=args.show_distance,
    )


if __name__ == "__main__":
    main()
