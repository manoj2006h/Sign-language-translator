# SignLens — in-browser sign language detector

A fully client-side web version of the Python sign language detector in this repository.
Six signs (`Hello`, `I love you`, `No`, `Please`, `Thank you`, `Yes`) are recognized from a
webcam or a photo, entirely inside the browser. No frames, images or predictions ever leave
the machine, and there is no backend to run.

```
index.html          page structure
css/styles.css      visual design and responsive layout
js/config.js        signs, pipeline constants, defaults, hand connections
js/hand-tracker.js  MediaPipe HandLandmarker wrapper + bounding box
js/classifier.js    TensorFlow.js model loading, crop/pad/normalize, prediction
js/app.js           camera loop, smoothing, UI, message builder, photo mode
model/              Keras model converted to TensorFlow.js (model.json + shard)
models/             MediaPipe hand_landmarker.task
vendor/             tfjs and MediaPipe Tasks Vision runtime, vendored for offline use
samples/            six images from the training data, for camera-free testing
serve.py            zero-dependency local web server
```

## Run it

The app uses ES modules, `fetch()` and WebAssembly, so it must be served over HTTP
(opening `index.html` with `file://` will not work). From this folder:

```bash
python3 serve.py
```

That starts `http://localhost:8000/` and opens it in your default browser. Options:

```bash
python3 serve.py 9000            # different port
python3 serve.py --no-browser    # don't open a browser
```

Any static server works too, e.g. `python3 -m http.server 8000` or `npx serve .`.

Requirements: a modern desktop or mobile browser (Chrome, Edge, Firefox or Safari) with
WebGL. Camera access needs `localhost` or HTTPS. No Node, npm or Python packages are needed
at runtime.

## Using it

1. Click **Start camera** and allow camera access, or
2. click a sample photo / **Upload** a picture — no camera required.

The detector draws the 21-point hand skeleton and predicts the sign. Hold a sign steady to
fill the stability bar; when confidence passes the threshold for the hold time the sign is
added to the message automatically. The message can be copied or spoken aloud.

| Shortcut | Action |
| --- | --- |
| `Space` | Pause / resume detection |
| `M` | Mirror the camera |
| `L` | Show / hide the hand skeleton |
| `C` | Clear the message |
| `U` | Upload a photo |

Settings (camera, confidence threshold, hold time, mirror, skeleton) are stored in
`localStorage` under `signlens.settings.v1`; **Reset** restores the defaults.

## How it works

The browser pipeline mirrors `test.py` + `datacollection.py`:

1. **Hand detection** — MediaPipe Tasks Vision `HandLandmarker` returns 21 normalized
   landmarks per hand, equivalent to cvzone's `HandDetector`.
2. **Bounding box** — min/max of the landmarks in source pixels, matching cvzone's
   `findHands(..., draw=False)` + `hand["bbox"]`.
3. **Crop** — the box grown by `20 px` on each side (`offset = 20`).
4. **Pad to a square** — a white `300 × 300` canvas (`imgSize = 300`), positioned from the
   raw bounding-box aspect ratio, exactly like cvzone's `Classifier` preprocessing.
5. **Resize** — `224 × 224`, the model input size.
6. **Normalize** — `(pixel / 127) - 1`, matching cvzone.
7. **Predict** — TensorFlow.js `loadLayersModel` runs the converted Keras model.

Predictions are averaged over the last few frames to stop flicker, and classification is
rate-limited so the page stays responsive.

The bundled samples are already the `300 × 300` white-padded crops produced by
`datacollection.py`, so they are classified directly (resized to `224 × 224`); only live
camera frames and uploaded photos go through hand detection and cropping. This avoids
cropping an already-cropped image twice.

The original Python code feeds OpenCV BGR frames; the browser works in RGB. The converted
model was validated against the training images in RGB and returns the correct class with
~1.0 confidence for all six signs.

### Model

- Source: `converted_keras/keras_model.h5` + `converted_keras/labels.txt`
- Converted with `tensorflowjs` 4.21.0 to `model/model.json` + `model/group1-shard1of1.bin`
- Input `224 × 224 × 3`, six outputs in label order:
  `0 Hello, 1 Iloveyou, 2 No, 3 Please, 4 Thankyou, 5 Yes`

To regenerate the web model from a retrained Keras model:

```bash
pip install tensorflowjs
tensorflowjs_converter --input_format keras \
  ../converted_keras/keras_model.h5 model/
```

Keep `js/config.js` signs in the same order as `labels.txt`.

## Troubleshooting

- **“This page must be served over HTTP”** — use `python3 serve.py` instead of double-clicking
  `index.html`.
- **Camera does not start** — allow camera permission, close other apps using the camera, and
  use `localhost`/HTTPS. On macOS check System Settings → Privacy & Security → Camera.
- **Models fail to load** — make sure `model/`, `models/` and `vendor/` were copied along with
  the HTML/CSS/JS files.
- **Slow predictions** — lower the camera resolution, close heavy tabs, or disable the
  skeleton overlay. WebGL is required for good performance.
- **Wrong predictions** — the model was trained on a small set of hand shapes against a plain
  background in good light. Keep one hand in frame, fill a good part of the view, and mirror
  the image if you are using a front-facing camera.

## Credits

- Hand tracking: [MediaPipe Tasks Vision](https://developers.google.com/mediapipe) (Apache 2.0)
- Inference: [TensorFlow.js](https://www.tensorflow.org/js) (Apache 2.0)
- Model and training pipeline: this repository's Teachable Machine / cvzone project
- Sample images: frames from the project's own training data
