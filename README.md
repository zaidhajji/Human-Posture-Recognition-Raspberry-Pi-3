# Real-Time Human Posture Recognition on Raspberry Pi 3

Multi-person posture recognition (**standing, sitting, lying, bending**) at the edge, using YOLO11n-pose (NCNN) and a Random Forest classifier, with live feedback on an LCD and an LED.

## 🎥 Project Demonstration

### Quick Preview (20 seconds)

![Project Demo](docs/videos/demo.gif)

### Full Demonstration Video

▶️ [Watch the Full Demo Video](docs/videos/demo.mp4)

## Features

- Detects and classifies up to 8 people per frame
- IoU tracking with a 7-frame majority vote to stabilise each label
- All inference runs on the Raspberry Pi (no cloud)
- Random Forest reimplemented in pure NumPy, so the Pi does not need scikit-learn
- 16x2 I2C LCD shows the first 4 people (left to right); LED reports whether anyone is up

## Architecture

The webcam is on a **laptop**, which sends JPEG frames to the Pi over HTTP. The Pi does all the processing and returns the results, which the laptop draws on screen.

```mermaid
flowchart LR
    subgraph Laptop["Laptop (client)"]
        CAM[Webcam] --> CAP["Resize to 320 px<br>JPEG encode"]
        UI[Boxes, skeletons, labels]
    end
    subgraph Pi["Raspberry Pi 3 (server)"]
        API["Flask /pose"] --> POSE["YOLO11n-pose<br>NCNN, 320x256"]
        POSE --> FEAT["Feature extraction<br>40 features"]
        FEAT --> RF["Random Forest<br>100 trees"]
        RF --> TRK["IoU tracker<br>7-frame vote"]
        TRK --> LCD[16x2 LCD]
        TRK --> LED[LED]
    end
    CAP -- "HTTP POST (JPEG)" --> API
    TRK -- "JSON" --> UI
```

<details>
<summary>Simplified processing pipeline</summary>

<img src="docs/architecture/mermaid-diagram-new.png" alt="Simplified processing pipeline" width="600">

The camera is connected through the laptop client, as shown in the diagram above.
</details>

### Processing steps

| Step | Description | File |
|---|---|---|
| Pose estimation | 17 COCO keypoints per person, with non-maximum suppression | `server.py`, `server_multi.py` |
| Features | 12 body keypoints normalised by torso length, visibility flags, torso angle, knee angle, hip-knee height, aspect ratio | `features.py` |
| Classification | Random Forest (100 trees, max depth 10) | `rf_numpy.py` |
| Smoothing | IoU matching and majority vote over 7 frames | `server_multi.py` |
| Outputs | LCD text and LED state | `server_multi.py`, `led.py` |

A person whose shoulders or hips are not visible is labelled `unknown`.

## Hardware

![Raspberry Pi 3, LCD and LED](docs/photos/hardware_setup.jpg)

| Component | Connection |
|---|---|
| Raspberry Pi 3 Model B+ | Server |
| LCD 16x2 with I2C backpack (PCF8574, `0x27`) | VCC: 5V, GND: GND, SDA: GPIO2 (pin 3), SCL: GPIO3 (pin 5) |
| LED with series resistor | GPIO17 (pin 11) and GND |
| Laptop with webcam | Same network as the Pi |

**LED rule:** ON if at least one detected person is not lying; OFF if everyone is lying or nobody is visible.

## Getting started

### 1. Raspberry Pi (server)

Enable I2C with `sudo raspi-config`, then:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy opencv-python-headless ncnn flask RPLCD smbus2 gpiozero
python server_multi.py
```

### 2. Laptop (client)

```bash
pip install numpy opencv-python requests
URL=http://<pi-address>:5000/pose python live_multi.py
```

Press `q` to quit.

## Training

The classifier is trained on images from the POLAR posture dataset plus our own captures. The dataset is not included in this repository.

```bash
pip install -r requirements.txt ncnn flask ultralytics
mkdir -p dataset/{standing,sitting,lying,bending}
python sort_polar.py          # extract the 4 classes from POLAR (placed in raw/)
python collect.py             # capture your own images
SAVE=1 python train_cv.py     # grouped 5-fold cross-validation, then training
cp posture_rf_yolo11n-pose_ncnn_model.joblib posture_rf.joblib
python export_rf.py           # export to rf_arrays.npz for the Pi
```

## Performance

In the demo video, the Pi takes roughly **190–280 ms per frame**, about **3.5–4.5 pose FPS**.

## Limitations

- Partially hidden people (for example, legs behind a table) can be misclassified, often as `sitting`.
- Unusual viewpoints and fast movements reduce accuracy.

## Project structure

```
├── server.py, server_multi.py   # Pi inference server
├── live_multi.py                # laptop client
├── features.py, rf_numpy.py     # features and classifier
├── led.py                       # LED control
├── train_cv.py, train.py        # training
├── collect.py, sort_polar.py    # dataset preparation
├── check_*.py, compare*.py      # validation scripts
├── export_rf.py                 # model export
├── rf_arrays.npz, posture_rf.joblib
├── yolo11n-pose_ncnn_model/     # pose model
└── docs/                        # images and video
```

## Credits

Pose model: [Ultralytics YOLO11](https://docs.ultralytics.com), licensed under AGPL-3.0. Inference: [NCNN](https://github.com/Tencent/ncnn).
