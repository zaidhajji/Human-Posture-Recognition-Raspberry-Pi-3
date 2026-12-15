
# Real-Time Human Posture Recognition on Raspberry Pi 3

### Multi-Person Human Posture Detection and Classification Using Edge AI

<p align="center">
  <strong>Computer Vision | Machine Learning | Edge AI | Embedded Systems</strong>
</p>

A real-time human posture recognition system designed to detect, track, and classify multiple people using **YOLO11n-Pose (NCNN)** and **Random Forest**, deployed on a Raspberry Pi 3.

The system recognizes four main human postures:

- Standing
- Sitting
- Lying
- Bending

It combines computer vision, machine learning, and embedded hardware to provide real-time posture recognition with visual feedback through an LCD display and an LED indicator.

**All AI inference is performed locally on the Raspberry Pi without cloud processing.**

---

## 🎥 Project Demonstration

### Quick Preview (30 seconds)

![Project Demo](docs/videos/demo.gif)

### Full Demonstration Video

▶️ [Watch the Full Project Demonstration](docs/videos/demo.mp4)

---

## 🚀 Key Features

- Detects and classifies up to **8 people per frame**.
- Recognizes four human postures: Standing, Sitting, Lying, and Bending.
- Uses YOLO11n-Pose with the NCNN inference framework.
- Extracts 40 body-related features for posture classification.
- Uses a Random Forest classifier with 100 decision trees.
- Tracks people using IoU-based matching.
- Stabilizes predictions using a 7-frame majority voting system.
- Performs AI inference locally on the Raspberry Pi.
- Uses a pure NumPy implementation of Random Forest.
- Displays posture information on a 16×2 I2C LCD.
- Uses an LED indicator to show the detected posture status.

---

## 🎯 Project Objectives

The main objectives of this project are:

- Develop a real-time human posture recognition system.
- Detect and classify multiple people simultaneously.
- Apply deep learning for human pose estimation.
- Use machine learning for posture classification.
- Deploy lightweight AI models on Raspberry Pi.
- Implement multi-person tracking and prediction stabilization.
- Display recognition results through an LCD.
- Provide visual feedback using an LED.
- Explore Edge AI applications on embedded systems.

---

## 🧍 Recognized Human Postures

| Posture | Description |
|---|---|
| **Standing** | A person in an upright position. |
| **Sitting** | A person in a seated position. |
| **Lying** | A person in a horizontal position. |
| **Bending** | A person bending their upper body. |

If the shoulders or hips are not sufficiently visible, the system can classify the person as `unknown`.

---

## 🏗️ Architecture

The project follows a **client-server architecture** in which a laptop captures webcam images and sends them to a Raspberry Pi for AI processing.

The Raspberry Pi performs all the main recognition tasks and returns the results to the laptop.

### System Overview

The system consists of two main parts:

**1. Laptop – Client**
- Captures real-time video using a webcam.
- Resizes frames to reduce transmission overhead.
- Encodes images into JPEG format.
- Sends frames to the Raspberry Pi through HTTP.
- Displays bounding boxes, skeletons, and posture labels.

**2. Raspberry Pi – Server**
- Receives images through a Flask HTTP API.
- Uses YOLO11n-Pose with NCNN to detect people and extract body keypoints.
- Extracts 40 posture-related features.
- Classifies each person using a Random Forest model.
- Tracks people using IoU-based matching.
- Stabilizes predictions using 7-frame majority voting.
- Updates the LCD display and LED indicator.
- Returns recognition results to the laptop in JSON format.

### Simplified Processing Pipeline

<details>
<summary><strong>View the Simplified System Architecture</strong></summary>

<br>

<img src="docs/architecture/mermaid-diagram-new.png" alt="Simplified Human Posture Recognition Architecture" width="600">

</details>

### Detailed Processing Workflow

```mermaid
flowchart LR
    subgraph Laptop["Laptop - Client"]
        A["Webcam"] --> B["Frame Resizing"]
        B --> C["JPEG Encoding"]
        H["Visual Display"]
    end

    subgraph Pi["Raspberry Pi 3 - Server"]
        D["Flask HTTP API"] --> E["YOLO11n-Pose / NCNN"]
        E --> F["Feature Extraction"]
        F --> G["Random Forest"]
        G --> I["IoU Tracking"]
        I --> J["7-Frame Majority Voting"]
        J --> K["16x2 LCD"]
        J --> L["LED Indicator"]
    end

    C -->|"HTTP POST - JPEG"| D
    J -->|"JSON Results"| H
```

### Processing Stages

| Stage | Description | Main File |
|---|---|---|
| Image Acquisition | Captures webcam frames | `live_multi.py` |
| Image Transmission | Sends JPEG images through HTTP | `live_multi.py` |
| Pose Estimation | Detects people and extracts 17 COCO keypoints | `server_multi.py` |
| Feature Extraction | Calculates 40 body-related features | `features.py` |
| Classification | Predicts one of four postures | `rf_numpy.py` |
| Multi-Person Tracking | Matches detections using IoU | `server_multi.py` |
| Prediction Stabilization | Applies 7-frame majority voting | `server_multi.py` |
| Hardware Output | Controls LCD and LED | `server_multi.py`, `led.py` |

---

## 🧠 Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Raspberry Pi 3 | Embedded processing platform |
| YOLO11n-Pose | Human pose estimation |
| NCNN | Lightweight neural network inference |
| Random Forest | Posture classification |
| NumPy | Numerical operations and classifier inference |
| OpenCV | Image processing and video capture |
| Flask | Client-server communication |
| Joblib | Model serialization |
| RPLCD | LCD control |
| SMBus2 | I2C communication |
| GPIO Zero | LED control |

---

## 🔌 Hardware Components

The project uses the following hardware components:

- Raspberry Pi 3 Model B+
- Laptop with webcam
- 16×2 LCD with I2C backpack (PCF8574)
- LED indicator
- Series resistor
- Jumper wires

### Hardware Setup

![Raspberry Pi Hardware Setup](docs/photos/hardware_setup.jpg)

### GPIO Connections

| Component | Raspberry Pi Connection |
|---|---|
| LCD VCC | 5V |
| LCD GND | GND |
| LCD SDA | GPIO2 (Pin 3) |
| LCD SCL | GPIO3 (Pin 5) |
| LED | GPIO17 (Pin 11) and GND through a resistor |

### LED Behavior

- **ON:** At least one detected person is not lying.
- **OFF:** All detected people are lying, or nobody is detected.

### LCD Output

The 16×2 LCD displays posture information for the first four detected people, ordered from left to right.

---

## ⚙️ Installation and Setup

### Requirements

- Raspberry Pi 3 Model B+
- Raspberry Pi OS
- Python 3
- Laptop with webcam
- Raspberry Pi and laptop connected to the same network
- LCD and LED connected to the Raspberry Pi

### 1. Clone the Repository

```bash
git clone https://github.com/zaidhajji/Human-Posture-Recognition-Raspberry-Pi-3.git

cd Human-Posture-Recognition-Raspberry-Pi-3
```

### 2. Raspberry Pi Setup (Server)

Enable I2C using:

```bash
sudo raspi-config
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install numpy opencv-python-headless ncnn flask RPLCD smbus2 gpiozero
```

### 3. Start the Recognition Server

Run the multi-person server:

```bash
python server_multi.py
```

### 4. Laptop Setup (Client)

Install the client dependencies:

```bash
pip install numpy opencv-python requests
```

Connect to the Raspberry Pi server:

```bash
URL=http://<PI_IP_ADDRESS>:5000/pose python live_multi.py
```

Replace `<PI_IP_ADDRESS>` with the actual Raspberry Pi IP address.

Make sure both devices are connected to the same network.

Press **Q** to stop the application.

---

## 🎓 Model Training

The Random Forest classifier is trained using images from the POLAR posture dataset and additional images collected for this project.

**Note:** The original dataset is not included in this repository.

### Training Workflow

**1. Prepare the Dataset**

```bash
mkdir -p dataset/{standing,sitting,lying,bending}
```

**2. Extract Dataset Images**

```bash
python sort_polar.py
```

**3. Collect Additional Images**

```bash
python collect.py
```

**4. Train and Evaluate the Classifier**

```bash
SAVE=1 python train_cv.py
```

This script performs grouped 5-fold cross-validation and trains the final classifier.

**5. Export the Model**

```bash
cp posture_rf_yolo11n-pose_ncnn_model.joblib posture_rf.joblib

python export_rf.py
```

The exported NumPy model is saved as `rf_arrays.npz` for lightweight inference on the Raspberry Pi.

### Training Configuration

| Parameter | Value |
|---|---|
| Classifier | Random Forest |
| Number of Trees | 100 |
| Maximum Tree Depth | 10 |
| Validation Method | Grouped 5-Fold Cross-Validation |
| Number of Classes | 4 |
| Feature Extraction | 40 features |
| Inference Implementation | Pure NumPy |

---

## 📊 Performance Evaluation

The system was tested using the Raspberry Pi processing pipeline.

### Observed Performance

| Metric | Result |
|---|---|
| Processing Time | Approximately 190–280 ms per frame |
| Pose Processing Speed | Approximately 3.5–4.5 FPS |
| Maximum Detected People | Up to 8 per frame |
| Recognized Postures | 4 |
| Prediction Stabilization | 7-frame majority voting |

*These values are approximate observations from the project demonstration. Actual performance may vary depending on hardware conditions and image complexity.*

### Classification Metrics

The Random Forest classifier is evaluated using grouped 5-fold cross-validation.

The following metrics can be used to evaluate classification quality:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Numerical evaluation results can be added after running the evaluation scripts. No unverified accuracy values are reported.

---

## ⚠️ Limitations

- Partially hidden people may be incorrectly classified, often as sitting.
- Unusual camera angles can reduce pose estimation accuracy.
- Poor lighting conditions may affect keypoint detection.
- Fast movements can affect tracking and classification stability.
- The LCD displays information for the first four people, although the system can process up to eight people per frame.
- Processing speed depends on hardware conditions and the number of detected people.

---

## 📁 Project Structure

```text
Human-Posture-Recognition-Raspberry-Pi-3/
│
├── check_own.py
├── check_rf.py
├── collect.py
├── compare.py
├── compare_multi.py
├── export_rf.py
├── features.py
├── led.py
├── live_multi.py
├── rf_numpy.py
├── server.py
├── server_multi.py
├── sort_polar.py
├── train.py
├── train_cv.py
│
├── rf_arrays.npz
├── posture_rf.joblib
│
├── yolo11n-pose_ncnn_model/
│
├── docs/
│   ├── photos/
│   │   └── hardware_setup.jpg
│   │
│   ├── videos/
│   │   ├── demo.mp4
│   │   └── demo.gif
│   │
│   └── architecture/
│       ├── mermaid-diagram-new.png
│       └── system_architecture.png
│
└── README.md
```

---

## 🔮 Future Improvements

- Improve posture classification accuracy.
- Optimize inference speed on Raspberry Pi.
- Improve detection under different lighting conditions.
- Enhance multi-person tracking reliability.
- Improve recognition of partially occluded people.
- Extend the system to recognize additional postures.
- Evaluate the system using additional datasets and environments.

---

## 📚 Credits and References

This project uses the following open-source technologies:

- [Ultralytics YOLO11 Documentation](https://docs.ultralytics.com/)
- [Tencent NCNN Framework](https://github.com/Tencent/ncnn)
- [OpenCV Documentation](https://docs.opencv.org/)
- [NumPy Documentation](https://numpy.org/)
- [Flask Documentation](https://flask.palletsprojects.com/)

### Dataset

The Random Forest classifier uses images from the POLAR posture dataset and additional images collected for this project.

### Licensing

YOLO11 is distributed under the AGPL-3.0 license. Refer to the original Ultralytics documentation for licensing requirements.

---

## 👨‍💻 Author

**Zaid Hajji**

GitHub: [@zaidhajji](https://github.com/zaidhajji)

### Project Repository

[Human Posture Recognition on Raspberry Pi 3](https://github.com/zaidhajji/Human-Posture-Recognition-Raspberry-Pi-3)

---

<p align="center">
  <strong>Human Posture Recognition on Raspberry Pi 3</strong>
  <br>
  Computer Vision | Machine Learning | Edge AI | Embedded Systems
  <br><br>
  <i>Bringing intelligent human posture recognition to embedded systems.</i>
</p>
