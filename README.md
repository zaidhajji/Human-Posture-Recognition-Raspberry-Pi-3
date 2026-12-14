
# Human Posture Recognition System

An intelligent Human Posture Recognition system designed to detect and classify human body postures using computer vision and deep learning.

The project uses YOLO Pose for human pose detection, extracts relevant body pose features, and classifies the detected posture. The system is designed to run on a Raspberry Pi 3 and provides visual feedback through an LED indicator.

## Project Overview

The main objective of this project is to develop a real-time human posture recognition system using a camera, computer vision, and machine learning techniques.

### Main Features

- Human detection and pose estimation.
- Body keypoint detection using YOLO Pose.
- Pose feature extraction.
- Human posture classification.
- Visual feedback through an LED indicator.
- Raspberry Pi 3 deployment.

## System Architecture

The following diagram illustrates the overall system architecture and the main processing stages.

![System Architecture](docs/architecture/mermaid-diagram-new.png)

### Main Processing Stages

1. The camera captures the scene.
2. The Raspberry Pi processes the input.
3. YOLO Pose detects human body keypoints.
4. Relevant features are extracted from the detected pose.
5. The classification stage identifies the human posture.
6. The classification result is displayed and the LED provides visual feedback.

## Project Demonstration

The following video demonstrates the Human Posture Recognition system in operation.

[![Human Posture Recognition Demo](docs/architecture/mermaid-diagram-new.png)](docs/videos/demo.mp4)

**[▶ Click here to watch the full demonstration video](docs/videos/demo.mp4)**

## Hardware Requirements

- Raspberry Pi 3.
- Camera module or compatible USB camera.
- LED indicator.
- Appropriate electronic connections and power supply.

## Software and Technologies

- Python.
- YOLO Pose.
- Computer Vision.
- Machine Learning.
- Raspberry Pi OS / Linux.

*The exact software dependencies and versions should be documented according to the project environment.*

## Project Structure

```text
posture-project/
│
├── docs/
│   ├── architecture/
│   │   └── mermaid-diagram-new.png
│   │
│   └── videos/
│       └── demo.mp4
│
├── README.md
│
└── ...
```

## System Workflow

The system follows a processing pipeline:

**Camera Input → Pose Detection → Feature Extraction → Posture Classification → Result Display and LED Feedback**

## Demonstration and Documentation

- **Architecture:** `docs/architecture/mermaid-diagram-new.png`
- **Demo Video:** `docs/videos/demo.mp4`

## Author

**Zaid Hajji**

## Repository

[Human Posture Recognition – Raspberry Pi 3](https://github.com/zaidhajji/Human-Posture-Recognition-Raspberry-Pi-3)
