# Human Posture Recognition on Raspberry Pi 3

<<<<<<< Updated upstream
Real-time human posture recognition using **YOLO** on **Raspberry Pi 3**, with display and LED feedback.
=======
Real-time human posture recognition system using **YOLO** on **Raspberry Pi 3**, with visual display feedback and LED indication.

## 1. Project Overview

This project recognizes four human postures in real time:
- **Standing**
- **Sitting**
- **Lying**
- **Bending**

When a posture is detected, the system provides visual feedback on a display and via an LED connected to the Raspberry Pi GPIO.

## 2. System Architecture

1. Camera captures live video frames.
2. Raspberry Pi 3 processes frames using Python + OpenCV.
3. YOLO detects human keypoints and classifies the posture.
4. The result is shown on the display.
5. The LED provides visual indication.

![System Architecture](docs/architecture.png)

## 3. Hardware Setup

![Hardware Setup](docs/photos/hardware_setup.jpg)

## 4. Detection Demonstration

![Detection Demo](docs/photos/detection_demo.jpg)

# Human Posture Recognition on Raspberry Pi 3

Real-time human posture recognition using **YOLO** on **Raspberry Pi 3**, with display and LED feedback.

## 1. Project Overview

The system detects four postures:
- Standing
- Sitting
- Lying
- Bending

## 2. System Architecture (Diagram)

![System Architecture](docs/architecture/mermaid-diagram-new.png)

## 3. Hardware Setup

![Hardware Setup](docs/photos/hardware_setup.jpg)

## 4. Demo Video

[![Watch Demo](docs/photos/hardware_setup.jpg)](docs/videos/demo.mp4)

👉 [Click here to watch the demo video](docs/videos/demo.mp4)

## 5. Technologies Used

- Raspberry Pi 3
- Python
- YOLO
- OpenCV
- Camera module
- LED
- Display

## 6. Installation

```bash
git clone https://github.com/zaidhajji/Human-Posture-Recognition-Raspberry-Pi-3.git
cd Human-Posture-Recognition-Raspberry-Pi-3
pip install -r requirements.txt🎥 **Demo Video:** [Watch the Demo Video](docs/videos/demo.mp4)

## 5. Supported Postures

| Posture | Description | LED Feedback |
|---|---|---|
| Standing | Person upright | ON / Specific pattern |
| Sitting | Person seated | ON / Specific pattern |
| Lying | Person horizontal | ON / Specific pattern |
| Bending | Person bending forward | ON / Specific pattern |

## 6. Technologies Used

- **Hardware:** Raspberry Pi 3, Camera Module, LED, Display
- **Software:** Python, OpenCV, YOLO (`yolo11n-pose_ncnn_model`), Random Forest (`posture_rf.joblib`)

## 7. Project Files

- `collect.py` / `features.py` — Data collection and feature extraction
- `train.py` / `train_cv.py` / `export_rf.py` — Model training and export
- `live_multi.py` / `server_multi.py` / `compare_multi.py` — Real-time inference and comparison
- `led.py` — LED control via GPIO
- `yolo11n-pose_ncnn_model/` — YOLO pose model files
- `docs/` — Architecture diagram, photos, and demo video

## 8. Installation & Usage

```bash
git clone https://github.com/zaidhajji/Human-Posture-Recognition-Raspberry-Pi-3.git
cd Human-Posture-Recognition-Raspberry-Pi-3
pip install -r requirements.txt
# Human Posture Recognition System
>>>>>>> Stashed changes

## 1. Project Overview

The system detects four postures:
- Standing
- Sitting
- Lying
- Bending

## 2. System Architecture (Diagram)

![System Architecture](docs/architecture.png)

## 3. Hardware Setup (Photo 1)

![Hardware Setup](docs/photos/hardware_setup.jpg)

## 4. Detection Result (Photo 2)

![Detection Demo](docs/photos/detection_demo.jpg)

## 5. Demo Video

[![Watch Demo](docs/photos/detection_demo.jpg)](docs/videos/demo.mp4)

👉 [Click here to watch the demo video](docs/videos/demo.mp4)

## 6. Technologies Used

- Raspberry Pi 3
- Python
- YOLO
- OpenCV
- Camera module
- LED
- Display

## 7. Installation

```bash
git clone https://github.com/zaidhajji/Human-Posture-Recognition-Raspberry-Pi-3.git
cd Human-Posture-Recognition-Raspberry-Pi-3
pip install -r requirements.txt
