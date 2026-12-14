# Human Posture Recognition on Raspberry Pi 3

A human posture recognition project designed for the Raspberry Pi 3. The project aims to detect and classify different human body postures using computer vision and machine learning.

## Project Overview

Human Posture Recognition is a computer vision system that identifies human postures from camera input.

The project focuses on recognizing four main postures:

- **Standing**
- **Sitting**
- **Lying**
- **Bending**

The system is designed to run on a Raspberry Pi 3 and includes visual output and LED indicators.

## Project Objectives

- Detect human body posture using computer vision.
- Recognize different human postures.
- Run the recognition system on Raspberry Pi 3.
- Display posture recognition results.
- Use an LED as a visual indicator.
- Explore lightweight AI models suitable for embedded systems.

## Technologies and Tools

- Python
- Raspberry Pi 3
- YOLO11n-Pose with NCNN model
- Random Forest
- OpenCV
- NumPy
- Joblib

*The exact libraries and model configuration should match the final implementation.*

## System Architecture

The following diagram illustrates the intended processing workflow:

![System Architecture](docs/architecture/system_architecture.png)

**Main processing stages:**

1. Camera captures the scene.
2. Raspberry Pi processes the input.
3. YOLO Pose detects human body keypoints.
4. Features are extracted from the detected pose.
5. The classification stage identifies the posture.
6. The result is displayed and the LED provides an indicator.

*Verify that this workflow matches the actual execution path of your code before final submission.*

## Recognized Human Postures

The system focuses on four posture categories:

| Posture | Description |
|---|---|
| Standing | Person is in an upright position. |
| Sitting | Person is seated. |
| Lying | Person is in a horizontal position. |
| Bending | Person is bending their body. |

## Hardware Setup

The project is designed for the following hardware:

- Raspberry Pi 3
- Camera
- LED indicator
- Display

### Hardware Photo

![Hardware Setup](docs/photos/hardware_setup.jpg)

## Project Demonstration

A video demonstration of the project:

[Watch the Project Demonstration](docs/videos/demo.mp4)

## Project Structure

```text
posture-project/
│
├── check_own.py
├── check_rf.py
├── collect.py
├── compare_multi.py
├── compare.py
├── export_rf.py
├── features.py
├── led.py
├── live_multi.py
├── rf_arrays.npz
├── posture_rf.joblib
├── rf_numpy.py
├── server_multi.py
├── server.py
├── sort_polar.py
├── train_cv.py
├── train.py
│
├── yolo11n-pose_ncnn_model/
│
├── docs/
│   ├── photos/
│   │   └── hardware_setup.jpg
│   │
│   ├── videos/
│   │   └── demo.mp4
│   │
│   └── architecture/
│       └── system_architecture.png
│
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/zaidhajji/Human-Posture-Recognition-Raspberry-Pi-3.git
```

Enter the project directory:

```bash
cd Human-Posture-Recognition-Raspberry-Pi-3
```

Install the required Python dependencies according to the project's environment and requirements.

## Running the Project

The repository contains scripts for posture detection, model training, feature extraction, and server execution.

Examples of the available scripts:

```bash
python train.py
```

```bash
python live_multi.py
```

```bash
python server.py
```

**Note:** These are example entry points from the repository. Use the appropriate script and arguments for your actual setup.

## Results

The objective is to recognize the following postures:

- Standing
- Sitting
- Lying
- Bending

The recognition result can be presented through the display, with an LED indicator.

## Future Improvements

- Improve posture classification accuracy.
- Optimize performance on Raspberry Pi 3.
- Test the system in different lighting conditions.
- Improve real-time processing speed.
- Extend the number of recognized postures.

## Author

**Zaid Hajji**

## Repository

GitHub: [Human Posture Recognition on Raspberry Pi 3](https://github.com/zaidhajji/Human-Posture-Recognition-Raspberry-Pi-3)

---

**Human Posture Recognition on Raspberry Pi 3**  
Computer Vision and Machine Learning Project
