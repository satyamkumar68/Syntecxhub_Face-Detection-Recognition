"""
detect.py — Face Detection Module
==================================
Provides face detection using two backends:
  1. Haar Cascade (fast, lightweight, works on CPU)
  2. DNN-based SSD detector (more accurate, supports GPU)

Both methods return a list of bounding boxes [(x, y, w, h), ...] for
every face found in the input frame.
"""

import cv2
import numpy as np
import os

# ---------------------------------------------------------------------------
# Paths to pre-trained model files (bundled with OpenCV or downloaded)
# ---------------------------------------------------------------------------
_DIR = os.path.dirname(os.path.abspath(__file__))

# Haar cascade XML shipped with every OpenCV installation
HAAR_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# DNN model files — downloaded separately (see README)
DNN_PROTO_PATH = os.path.join(_DIR, "models", "deploy.prototxt")
DNN_MODEL_PATH = os.path.join(_DIR, "models", "res10_300x300_ssd_iter_140000.caffemodel")


# ========================== Haar Cascade Detector ==========================

class HaarFaceDetector:
    """
    Lightweight face detector using OpenCV's Haar Cascade classifier.

    Pros : Very fast, no extra downloads needed.
    Cons : Less accurate under extreme pose / lighting.
    """

    def __init__(self, scale_factor: float = 1.1, min_neighbors: int = 5,
                 min_size: tuple = (30, 30)):
        """
        Parameters
        ----------
        scale_factor : float
            How much the image size is reduced at each image scale.
        min_neighbors : int
            Higher values reduce false positives but may miss faces.
        min_size : tuple
            Minimum face size in pixels (width, height).
        """
        self.cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
        if self.cascade.empty():
            raise IOError(f"Could not load Haar cascade from {HAAR_CASCADE_PATH}")
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect(self, frame: np.ndarray) -> list:
        """
        Detect faces in a BGR frame.

        Returns
        -------
        list of (x, y, w, h) tuples — one per detected face.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Histogram equalisation improves detection under poor lighting
        gray = cv2.equalizeHist(gray)

        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        # detectMultiScale returns an ndarray or an empty tuple
        if len(faces) == 0:
            return []
        return [tuple(f) for f in faces]


# ============================= DNN Detector ================================

class DNNFaceDetector:
    """
    More accurate face detector using OpenCV's DNN module with a
    pre-trained Caffe SSD model (res10_300x300_ssd).

    Pros : Handles varied poses and lighting much better.
    Cons : Requires downloading ~10 MB model files (see README).
    """

    def __init__(self, confidence_threshold: float = 0.5):
        """
        Parameters
        ----------
        confidence_threshold : float
            Minimum confidence score to consider a detection valid.
        """
        if not os.path.isfile(DNN_PROTO_PATH) or not os.path.isfile(DNN_MODEL_PATH):
            raise FileNotFoundError(
                "DNN model files not found. Please download them — "
                "see README for instructions.\n"
                f"  Expected: {DNN_PROTO_PATH}\n"
                f"           {DNN_MODEL_PATH}"
            )
        self.net = cv2.dnn.readNetFromCaffe(DNN_PROTO_PATH, DNN_MODEL_PATH)
        self.confidence_threshold = confidence_threshold

    def detect(self, frame: np.ndarray) -> list:
        """
        Detect faces in a BGR frame.

        Returns
        -------
        list of (x, y, w, h) tuples — one per detected face.
        """
        h, w = frame.shape[:2]

        # Prepare a 300×300 blob for the SSD network
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            scalefactor=1.0,
            size=(300, 300),
            mean=(104.0, 177.0, 123.0),
        )
        self.net.setInput(blob)
        detections = self.net.forward()

        boxes = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence < self.confidence_threshold:
                continue

            # Scale bounding-box coordinates back to the original frame
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)

            # Clamp to frame boundaries
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            boxes.append((x1, y1, x2 - x1, y2 - y1))

        return boxes


# ======================== Factory / Convenience ============================

def get_detector(backend: str = "haar", **kwargs):
    """
    Factory function — returns the requested detector instance.

    Parameters
    ----------
    backend : str
        "haar" for HaarFaceDetector, "dnn" for DNNFaceDetector.
    **kwargs
        Forwarded to the detector constructor.
    """
    backend = backend.lower()
    if backend == "haar":
        return HaarFaceDetector(**kwargs)
    elif backend == "dnn":
        return DNNFaceDetector(**kwargs)
    else:
        raise ValueError(f"Unknown backend '{backend}'. Choose 'haar' or 'dnn'.")


def draw_detections(frame: np.ndarray, faces: list,
                    color: tuple = (0, 255, 0), thickness: int = 2) -> np.ndarray:
    """
    Draw bounding boxes on *frame* (in-place) and return it.

    Parameters
    ----------
    frame : np.ndarray
        BGR image.
    faces : list of (x, y, w, h)
        Detected face rectangles.
    color : tuple
        BGR color for the rectangle.
    thickness : int
        Line thickness.
    """
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
    return frame


# ======================== Standalone demo ==================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Face detection demo")
    parser.add_argument("--backend", default="haar", choices=["haar", "dnn"],
                        help="Detection backend (default: haar)")
    parser.add_argument("--source", default="0",
                        help="Video source — 0 for webcam, or path to video/image")
    args = parser.parse_args()

    detector = get_detector(args.backend)

    # Determine source type
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {args.source}")
        exit(1)

    print(f"[INFO] Using '{args.backend}' detector. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = detector.detect(frame)
        draw_detections(frame, faces)

        cv2.imshow("Face Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
