# Sign Language Translator

A web-based sign language recognition project that detects hand gestures and predicts common sign language phrases in real time.

**Live demo:** https://signdetect.manojh.in

## Overview

This project uses a hand landmark detection pipeline and a trained classifier to recognize a small set of sign language gestures from a webcam/image input.

The frontend runs fully in the browser using:
- **MediaPipe Tasks Vision** for hand landmark detection
- **TensorFlow.js** for gesture classification

## Supported Signs

- Hello
- I Love You
- No
- Please
- Thank You
- Yes

## Project Structure

```text
.
├── frontend/                 # Static web app (deployed on Vercel)
│   ├── index.html
│   ├── css/
│   ├── js/
│   ├── model/                # TFJS model files
│   ├── models/               # MediaPipe hand landmarker model
│   ├── samples/              # Sample sign images
│   └── serve.py              # Local static server
├── converted_keras/          # Keras model + labels (for Python/local testing)
│   ├── keras_model.h5
│   └── labels.txt
├── Data/                     # Collected training data (images)
├── datacollection.py         # Script for collecting hand sign images
├── test.py                   # Local webcam test using OpenCV + cvzone
├── hand_landmarker.task      # MediaPipe hand landmarker task file
└── requirements.txt          # Python dependencies
```

## Run the Frontend Locally

The frontend must be served over HTTP (not opened as a `file://` page).

```bash
cd frontend
python3 serve.py
```

Then open:

```text
http://localhost:8000
```

## Run the Local Python Webcam Test

The Python script uses OpenCV + cvzone + the Keras model for local webcam-based testing.

1. Create and activate a virtual environment (optional but recommended)
2. Install dependencies
3. Run the script

```bash
pip install -r requirements.txt
python test.py
```

> Note: `test.py` uses a local webcam (`cv2.VideoCapture(0)`) and loads the model from `converted_keras/`.

## Data Collection

`datacollection.py` can be used to capture hand sign images for building/updating the dataset.

```bash
python datacollection.py
```

## Tech Stack

- **Frontend:** HTML, CSS, JavaScript
- **Browser ML:** TensorFlow.js, MediaPipe Tasks Vision
- **Python (local scripts):** OpenCV, cvzone, TensorFlow/Keras, NumPy

## Deployment

- Frontend deployed on Vercel: https://signdetect.manojh.in

## Notes

- This is a mini-project/demo for recognizing a limited set of signs.
- Prediction quality depends on lighting, camera angle, and hand visibility.
