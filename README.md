[Python projects](https://github.com/satyamkumar68/satyamkumar68/blob/main/LEARNING.md) &nbsp; / &nbsp; Computer vision

# Face Detection and Recognition

[Detection](detect.py) locates a face. [Recognition](recognize.py) compares it with registered examples. Use consenting participants and keep local images and trained models private. Treat every match as a prediction.


## Features

| Feature | Description |
|---|---|
| **Dual detection backends** | Haar Cascade (fast, built-in) and DNN SSD (more accurate) |
| **Dual recognition backends** | OpenCV LBPH (zero installs) or dlib 128-d embeddings (more accurate) |
| **Auto backend selection** | Automatically uses the best available recognition backend |
| **Real-time recognition** | Live webcam feed with labelled bounding boxes |
| **Multi-face support** | Detects and recognizes multiple faces per frame |
| **Interactive enrollment** | Register new people via webcam with auto-capture |
| **Persistent database** | Survives restarts (`.pkl` embeddings or `.yml` LBPH model) |
| **Keyboard shortcuts** | Toggle FPS, distance display, rebuild DB on-the-fly |

---

## Project Structure

```
Face Detection & Recognition/
├── main.py               # Real-time webcam pipeline
├── detect.py             # Face detection (Haar / DNN backends)
├── recognize.py          # Recognition (LBPH / dlib backends)
├── register_face.py      # Enroll new people via webcam
├── requirements.txt      # Python dependencies
├── README.md             # This file
├── known_faces/
│   ├── images/           # Raw face images (one sub-folder per person)
│   ├── embeddings.pkl    # Deep-embedding DB (face_recognition backend)
│   ├── lbph_model.yml    # LBPH trained model (OpenCV backend)
│   └── lbph_labels.pkl   # LBPH label map
└── models/               # (Optional) DNN model files for --backend dnn
```

---

## Setup

### Quick Start (Works Immediately)

```bash
pip install opencv-python opencv-contrib-python numpy
```

That's it! The system will use **OpenCV LBPH** for recognition — no C++ build tools needed.

### Optional: Deep-Learning Recognition

For higher accuracy, install `face_recognition` (requires CMake + Visual Studio C++ Build Tools on Windows):

```bash
pip install cmake
# Install Visual Studio Build Tools with "Desktop development with C++" workload
# from: https://visualstudio.microsoft.com/visual-cpp-build-tools/
pip install dlib face-recognition
```

The system auto-detects and uses the best available backend.

### Optional: DNN Face Detector

For more accurate face *detection* (separate from recognition), download the Caffe SSD model:

```bash
mkdir models
curl -o models/deploy.prototxt https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt
curl -o models/res10_300x300_ssd_iter_140000.caffemodel https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel
```

---

## Usage

### Step 1: Enroll People

```bash
# Interactive (prompts for name)
python register_face.py

# With arguments
python register_face.py --name "Alice" --samples 10
```

**Keyboard controls during enrollment:**
| Key | Action |
|-----|--------|
| `SPACE` | Capture a sample |
| `A` | Toggle auto-capture |
| `Q` | Quit |

### Step 2: Run Real-Time Recognition

```bash
# Default settings
python main.py

# DNN detector + show confidence scores
python main.py --backend dnn --show-distance

# Adjust matching strictness
python main.py --tolerance 0.4           # dlib backend
python main.py --lbph-threshold 60       # LBPH backend

# Process a video file
python main.py --source video.mp4
```

**Keyboard controls during recognition:**
| Key | Action |
|-----|--------|
| `Q` | Quit |
| `D` | Toggle distance/confidence display |
| `R` | Rebuild database from images |

### Alternative: Register via Image Files

1. Create folder: `known_faces/images/<PersonName>/`
2. Add face photos (`.jpg`, `.png`)
3. Rebuild: `python recognize.py`

---

## Recognition Backends Comparison

| Feature | OpenCV LBPH | face_recognition (dlib) |
|---|---|---|
| **Install** | `pip install opencv-contrib-python` | Needs CMake + Visual Studio C++ |
| **Accuracy** | Good for controlled settings | Excellent across conditions |
| **Speed** | Very fast | Moderate |
| **Model size** | ~KB | ~30 MB |
| **Matching metric** | Confidence (lower = better) | Euclidean distance (lower = better) |
| **Default threshold** | 70.0 | 0.5 |

---

## Parameters

| Parameter | Default | Description |
|---|---|---|
| `--backend` | `haar` | Detection: `haar` (fast) or `dnn` (accurate) |
| `--tolerance` | `0.5` | Dlib matching — lower = stricter |
| `--lbph-threshold` | `70.0` | LBPH matching — lower = stricter |
| `--samples` | `5` | Enrollment capture count |
| `--source` | `0` | Webcam index or video file path |

---

## Troubleshooting

| Issue | Solution |
|---|---|
| `dlib` won't install | Use the LBPH fallback (it works without dlib). Or install Visual Studio Build Tools. |
| `cv2.face` not found | Install `opencv-contrib-python` (not just `opencv-python`). |
| No faces detected | Ensure good lighting, face camera directly. Try `--backend dnn`. |
| Poor recognition | Enroll more samples (`--samples 10+`), vary angles/lighting. |
| Low FPS | Use `--backend haar`. |

---

## License

This project is for educational purposes.

