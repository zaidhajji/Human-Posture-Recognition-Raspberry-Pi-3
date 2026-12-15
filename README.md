# Real-Time Multi-Person Posture Recognition on Raspberry Pi 3B+

### YOLO11n-Pose (NCNN) + Random Forest — Edge AI for standing / sitting / bending / lying

<p align="center">
  <strong>Computer Vision | Machine Learning | Edge AI | Embedded Systems</strong>
</p>

> Mini-project technical report — Topic 2: *Human Posture Recognition on Raspberry Pi*
> Higher Institute of Computer Science · Third year – Embedded Systems · Academic year 2026–2027
> **Authors:** Rania Ladhari, Med Firas Louhichi, Zaid Hajji, Oussema Tebai
> **Supervisor:** Ms. Sarra Ben Hlima

![Project Demo](docs/videos/demo.gif)

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Methodology](#2-methodology)
   - [2.1 System architecture](#21-general-system-architecture)
   - [2.2 Software workflow](#22-software-workflow)
   - [2.3 Hardware setup](#23-hardware-setup)
   - [2.4 YOLO model description](#24-yolo-model-description)
   - [2.5 Training procedure](#25-training-or-fine-tuning-procedure)
3. [Results and Evaluation](#3-results-and-evaluation)
4. [Conclusion and Perspectives](#4-conclusion-and-perspectives)
5. [Installation and Quick Start](#5-installation-and-quick-start)
6. [Project Structure](#6-project-structure)
7. [References](#7-references)

---

## Abstract

This project recognises the posture of **every person** in a live video stream as **standing, sitting, bending or lying**. A laptop webcam sends frames over the network to a **Raspberry Pi 3B+**, which runs the pre-trained **YOLO11n-pose** network (NCNN format, 320 × 256 input) to detect people and their 17 body keypoints. A 40-dimensional geometric feature vector is computed per person and classified by a **Random Forest** trained by the group on **4 159 labelled images**. The forest is exported to plain **NumPy arrays**, so the Pi needs neither PyTorch nor scikit-learn. A greedy **IoU tracker** and a **7-frame majority vote** stabilise the labels. Results are shown on the laptop, on a **16×2 I2C LCD** and via an **LED on GPIO17**.

### Key figures

| Item | Value |
|---|---|
| Detector | YOLO11n-pose, ≈ 2.9 M parameters, NCNN FP32, 320 × 256 |
| Classifier | Random Forest, 100 trees, depth ≤ 10, 40 features |
| Held-out accuracy (session-grouped 5-fold CV) | **85.0 %** (70.1 % on the group's own recordings) |
| Macro-averaged F1-score | **0.84** |
| Server time per frame on the Pi (2 threads) | ≈ **200 ms** |
| End-to-end throughput | **4–4.5 FPS** |
| Pi output vs. laptop reference | 100 % identical labels on 149 images |

---

## 1. Introduction

### 1.1 Context

**Edge AI** means running machine-learning inference close to the sensor instead of sending data to a remote cloud. It reduces latency and bandwidth, keeps images private (they never leave the local network) and keeps the system working without Internet access.

**Computer vision** is central in safety monitoring, healthcare, assisted living, robotics and automation. Models of the **YOLO** family [1] detect people and, in their pose variants, estimate body keypoints in a single pass.

**Low-cost boards such as the Raspberry Pi** [7] are attractive: they are cheap, small, low-power, well documented, and expose GPIO and I2C to drive actuators. Their CPU and memory are limited, so the model size, input resolution and software architecture must be chosen carefully.

**Real-time processing matters:** an alert about a person lying on the floor (possible fall) is only useful if it arrives within seconds, and labels must not flicker from frame to frame.

### 1.2 Project Topic

The system recognises the posture of every visible person in a live stream.

**Use case:** monitoring a room (an elderly person's room, a workshop, a laboratory) and signalling at a glance whether people are upright or lying. Results appear on the laptop screen, on a 16×2 LCD attached to the Pi (up to four people, numbered left to right) and on an LED (GPIO17), which is **ON** while at least one person is not lying and **OFF** when everybody visible is lying.

### 1.3 Problem Statement

For each person in each frame, the system must decide one of four postures, fast enough for live use, with labels stable over time.

| Constraint | Detail |
|---|---|
| Limited hardware | The subject proposes a Raspberry Pi 4; the board available is a **Pi 3B+** (4 × Cortex-A53 @ 1.4 GHz, 1 GB RAM, no GPU/NPU), noticeably slower |
| Software footprint | PyTorch/Ultralytics cannot be installed on the Pi (a first attempt filled the 16 GB SD card) → light inference stack required |
| No display on the Pi | Camera and screen are on the laptop |
| Scene | Several people, indoor lighting, partial occlusion, people partly outside the image |
| Stability | Labels must not change at every frame |
| Connectivity | Ethernet, laptop hotspot or router Wi-Fi depending on the demo location |

YOLO only detects people and keypoints — it does **not** output a posture class. The decision *standing / sitting / bending / lying* is made by a second stage trained by the group (Section 2.5).

### 1.4 Objectives

1. Install an OS on the Raspberry Pi and run a YOLO pose model on it.
2. Process frames from a live camera.
3. Train a posture classifier and run it on the Pi with **exactly the same results** as on the laptop.
4. Handle several people with tracking and temporal smoothing.
5. Provide outputs on the laptop, an I2C LCD and an LED.
6. Provide Ethernet, hotspot and router Wi-Fi connectivity.
7. Measure accuracy, latency, FPS, CPU, RAM and temperature.

---

## 2. Methodology

### 2.1 General System Architecture

The system follows the common pipeline **Camera → Preprocessing → YOLO detection → Post-processing → Application output**, split between a laptop (client) and the Raspberry Pi (server).

```mermaid
flowchart LR
    subgraph Laptop["Laptop - Client"]
        A["Webcam 640x480"] --> B["Resize to 320 px wide"]
        B --> C["JPEG q=80 + HTTP POST"]
        H["Display: boxes, skeletons, labels"]
    end

    subgraph Pi["Raspberry Pi 3B+ - Server"]
        D["Flask HTTP API"] --> P["Letterbox 320x256, RGB, /255"]
        P --> E["YOLO11n-pose / NCNN (2 threads)"]
        E --> N["Threshold 0.25 + NMS 0.7"]
        N --> F["40 features"]
        F --> G["Random Forest (NumPy)"]
        G --> I["IoU tracker"]
        I --> J["7-frame majority vote"]
        J --> K["LCD 16x2"]
        J --> L["LED GPIO17"]
    end

    C -->|"JPEG"| D
    J -->|"JSON"| H
```

| Block | Implementation |
|---|---|
| **Camera** | Laptop webcam. The Pi has no screen, so frames are downscaled to 320 px wide and JPEG-encoded (quality 80) before an HTTP POST to the Pi |
| **Preprocessing** | Letterbox resize to 320 × 256 (aspect ratio kept, grey border value 114, as Ultralytics does), BGR→RGB, scaling to [0, 1] |
| **YOLO detection** | YOLO11n-pose outputs a 56 × 1680 tensor: 1 680 candidates (strides 8/16/32), each with 4 box values, 1 person score and 17 × 3 keypoint values (x, y, confidence) in COCO order |
| **Post-processing** | Score threshold 0.25, NMS (IoU 0.7), max 8 people, boxes/keypoints mapped back to the original image |
| **Application output** | JSON to the laptop, 16×2 LCD, LED |

#### Decision logic (how YOLO outputs become a posture)

1. If a shoulder or hip has confidence < 0.25 → label **`unknown`** (body not visible enough).
2. Otherwise a **40-dimensional feature vector** is computed and the Random Forest returns the raw posture and its probability.
3. A **greedy IoU tracker** gives each person a stable identity (match if IoU ≥ 0.2; track deleted after 5 frames without a match).
4. The displayed label is the **most frequent of the last 7 raw labels** of that track (majority vote), which removes isolated errors.

**LED rule:** ON if at least one person's smoothed label is *not* `lying` (`unknown` counts as not lying); OFF if everybody visible is lying or nobody is visible (configurable with `NOPERSON_ON=1`).

### 2.2 Software Workflow

#### Step 1 — Model preparation

- **Pi OS:** Raspberry Pi Imager on a 16 GB microSD (hostname, user, SSH, Wi-Fi country set in advanced settings). Installed OS: **Debian GNU/Linux 13 (trixie)**, headless.
- **Laptop environment** (Ultralytics/PyTorch on the laptop only):

```bash
python3 -m venv ~/posture-env
source ~/posture-env/bin/activate
pip install ultralytics opencv-python numpy requests scikit-learn joblib flask ncnn
```

- **Model conversion:** the pre-trained `yolo11n-pose.pt` is exported to **NCNN** (ARM NEON optimised, only the small `ncnn` package needed on the Pi):

```python
from ultralytics import YOLO
YOLO("yolo11n-pose.pt").export(format="ncnn", imgsz=[256, 320])  # [height, width]
# -> yolo11n-pose_ncnn_model/ : model.ncnn.param (307 layers), model.ncnn.bin (11.5 MB)
```

#### Step 2 — Input data handling

- **Live frames:** `live_multi.py` reads the webcam with OpenCV. A background thread always sends the **most recent** frame and drops older ones, so latency does not accumulate when the Pi is slower than the camera.
- **Dataset:** one folder per class (`dataset/bending|lying|sitting|standing`), made of public posture images and the group's own webcam recordings captured with `collect.py` (keys `s`, `t`, `l`, `b`). Total: **4 159 images**, of which **3 673** give a usable pose with the deployed model.

#### Step 3 — Posture features (`features.py`)

The 12 body keypoints (indices 5–16) are used; face keypoints are ignored.

| Group | Dim. | Definition |
|---|---|---|
| Normalised positions | 24 | `(p_k − h) / s` for k = 5..16, `h` = hip centre, `s` = shoulder–hip distance |
| Visibility flags | 12 | 1 if keypoint confidence > 0.25 |
| Torso angle | 1 | Angle between torso vector and vertical (0° upright, 90° horizontal) |
| Knee angle | 1 | Mean hip–knee–ankle angle of visible legs (−1 if none) |
| Hip–knee height | 1 | `|y_hip − mean(y_knees)| / s` (−1 if no knee) |
| Aspect ratio | 1 | Width / height of the box around visible keypoints |
| **Total** | **40** | Independent of the person's position, size and distance |

#### Step 4 — Running inference and post-processing on the Pi

`server.py` loads the NCNN network (Vulkan disabled, threads from `NT`) and implements the letterbox; `server_multi.py` adds multi-person decoding, classification, tracking and outputs.

```python
# Letterbox identical to Ultralytics
scale = min(SW / w, SH / h)                      # SW, SH = 320, 256
canvas = np.full((SH, SW, 3), 114, np.uint8)     # grey border
# Decoding, threshold and NMS
idx  = np.where(out[4] > MIN_SCORE)[0]           # confidence threshold 0.25
keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores[idx].tolist(), MIN_SCORE, 0.7)
# Tracking and vote
t["hist"].append(p["raw"])                       # deque(maxlen=7)
p["label"] = Counter(t["hist"]).most_common(1)[0][0]
```

People are sorted by the horizontal centre of their box and numbered left to right (P1, P2, …), which is the LCD order. A lock serialises requests so tracker state is never updated by two frames at once.

#### Step 5 — Output and visualisation

- **Laptop:** boxes and skeletons (one colour per track), `Pn: label probability`, number of people, pose FPS (responses in the last 2 s) and Pi processing time.
- **LCD:** four cells of 8 characters; a line is rewritten only when its text changes (saves I2C time). Example: `1:sit 2:stand` / `3:bend 4:lying`.
- **LED:** rule of Section 2.1, implemented in `led.py` with `gpiozero`.

### 2.3 Hardware Setup

#### Raspberry Pi configuration

| Item | Value |
|---|---|
| Board | Raspberry Pi 3B+ (BCM2837B0, 4 × Cortex-A53 @ 1.4 GHz, 1 GB LPDDR2) |
| Storage | 16 GB microSD |
| OS | Debian GNU/Linux 13 (trixie), headless (SSH) |
| Interfaces | I2C enabled (`raspi-config`) |
| Wi-Fi tuning | Power saving disabled via NetworkManager → ping avg/max **77/997 ms → 14/22 ms** |

```ini
# /etc/NetworkManager/conf.d/wifi-powersave-off.conf
[connection]
wifi.powersave = 2
```

#### Camera and additional devices

The camera is the **laptop webcam** (the Pi has no screen). Devices on the Pi:

| Device | Pi pin (physical) | Note |
|---|---|---|
| LCD VCC | 5 V (pin 2 or 4) | 16×2 HD44780 with PCF8574 I2C backpack |
| LCD GND | GND (pin 6) | |
| LCD SDA / SCL | GPIO2 (pin 3) / GPIO3 (pin 5) | I2C bus 1, address `0x27` |
| LED | GPIO17 (pin 11) → 220–470 Ω → anode | cathode to GND (pin 9), ≈ 3–6 mA |

![Wiring diagram](docs/architecture/wiring_diagram.png)
![Real hardware](docs/photos/hardware_setup.jpg)

> ⚠️ **Note:** the PCF8574 backpack is powered at 5 V, so its pull-ups pull SDA/SCL towards 5 V while the Pi GPIOs are 3.3 V. It worked during tests, but a level shifter (or removing the backpack pull-ups) is safer for long-term use.

#### Network configuration and fallbacks

| Priority | Connection | Use | Pi profile (metric) |
|---|---|---|---|
| 1 | Ethernet, laptop shares its connection (10.42.0.0/24) | Laboratory, lowest latency (ping ≈ 0.6 ms) | `Wired connection 1` (50) |
| 2 | 5 GHz hotspot of the laptop | Anywhere else | `posture-hs` (300) |
| 3 | Router Wi-Fi (2.4 GHz) | Backup | router profile (600) |

```bash
# Laptop: Ethernet sharing and hotspot
nmcli connection add type ethernet ifname eno1 con-name pi-eth ipv4.method shared
nmcli device wifi hotspot ifname wlo1 con-name posture-hs ssid posture-hs \
      password "HOTSPOT_PASSWORD" band a channel 36

# Pi: save Wi-Fi profile and set priorities (Ethernet > hotspot > router)
sudo nmcli connection add type wifi ifname wlan0 con-name posture-hs ssid posture-hs \
      wifi-sec.key-mgmt wpa-psk wifi-sec.psk "HOTSPOT_PASSWORD"
sudo nmcli connection modify "Wired connection 1" ipv4.route-metric 50
sudo nmcli connection modify posture-hs ipv4.route-metric 300 connection.autoconnectpriority 100

# Laptop: find the Pi's address
sudo cat /var/lib/NetworkManager/dnsmasq-wlo1.leases
```

The final live demonstration ran over the 5 GHz hotspot (Pi auto-connected at boot, 4–4.5 FPS received on the client).

#### Deployment of the application

```bash
# Pi: environment (reuses Debian packages; no PyTorch/Ultralytics/scikit-learn)
sudo apt install python3-venv python3-opencv python3-numpy python3-flask \
     i2c-tools python3-gpiozero python3-lgpio
python3 -m venv --system-site-packages ~/posture-env
source ~/posture-env/bin/activate
pip install ncnn RPLCD smbus2

# Laptop: transfer code, classifier arrays and NCNN model
scp server.py server_multi.py features.py rf_numpy.py led.py rf_arrays.npz <user>@<PI_IP>:~/
scp -r yolo11n-pose_ncnn_model <user>@<PI_IP>:~/

# Pi: start the server
NT=2 PORT=5000 nohup python server_multi.py > s0.log 2>&1 &

# Laptop: start the client
URL=http://<PI_IP>:5000/pose python live_multi.py
```

**Versions on the Pi:** ncnn 1.0.20261020 · NumPy 2.2.4 · OpenCV 4.10.0 · Flask 3.1.3 · gpiozero 2.0.1 · RPLCD 1.4.0 · smbus2 0.4.3

**Checks that inference works on the Pi:**

```bash
sudo i2cdetect -y 1        # the LCD must appear at address 27
head -5 s0.log             # banner: model yolo11n-pose_ncnn_model input: 320 x 256
python3 -c "from gpiozero import LED; import time; l=LED(17); l.on(); time.sleep(3); l.off()"
```

Equivalence with the laptop reference was then verified (see [Section 3.1.3](#313-equivalence-between-the-pi-and-the-laptop)).

#### Performance measurement on hardware

| Quantity | Method |
|---|---|
| **Latency** | `time.time()` before/after detection + classification + tracking + LCD + LED in `server_multi.py`, returned as `ms` in the JSON (excludes JPEG decoding and network) |
| **FPS** | Client counts responses received in the last 2 s ÷ 2 (end-to-end: includes JPEG encode, network, decode) |
| **CPU / RAM** | `top` / `htop`, `free -m` on the Pi while the client runs |
| **Temperature, clock, throttling** | `vcgencmd measure_temp`, `vcgencmd measure_clock arm`, `vcgencmd get_throttled` (`0x0` = OK, bit 0 = under-voltage now, bit 2 = throttled now, bits 16/18 = happened since boot) |

#### Hardware limitations

- **Speed:** the CPU is the bottleneck (no usable GPU/NPU); the 1 680-candidate network dominates the ≈ 200 ms budget, while the forest takes only ≈ 1 ms per person.
- **Memory:** the nano model (11.5 MB of weights) fits easily in 1 GB. What failed was installing PyTorch on the 16 GB card, not the RAM.
- **Temperature:** 44–46 °C in first tests, **57.5 °C after 10 h** of uptime (`get_throttled = 0x80000`: the 60 °C soft limit was reached at least once, no under-voltage). A heatsink or small fan is recommended for continuous use.
- **Power supply:** with a weak supply, `get_throttled` returned `0x50005` and the ARM clock dropped from 1 400 to 600 MHz (≈ 1.75× slower). An **official 5.1 V / 2.5 A supply is required**.

### 2.4 YOLO Model Description

| Property | Value |
|---|---|
| Version / variant | Ultralytics **YOLO11n-pose** (nano), pre-trained on COCO-Pose |
| Parameters | ≈ **2.9 M** (2.87 × 10⁶ FP32 values, 11.5 MB) |
| Compute | ≈ 7.6 GFLOPs at 640 × 640 → ≈ 1.5 GFLOPs at 320 × 256 |
| Format / input | NCNN, FP32, **320 × 256 (W × H)**, 2 threads |
| Output | Person boxes + 17 COCO keypoints in one pass |

**Why it suits the Pi:** it is the smallest YOLO11 pose model, it gives **keypoints** (exactly what a posture decision needs), and NCNN runs it on the ARM CPU without PyTorch. Larger variants (s, m) are several times heavier and were not used.

**Choice of the input size** — NCNN exports compared with the laptop reference (`.pt`, `imgsz=320`) on 149 own images (`compare.py`):

| Input size (W×H) | Same label as reference | Server time on the Pi |
|---|---|---|
| 256 × 256 | 83 % | ≈ 170 ms |
| 288 × 224 | 89 % | – |
| 320 × 320 | 92 % | ≈ 330 ms |
| **320 × 256 (adopted)** | **100 %** | **≈ 200 ms** |

320 × 256 is exactly the letterbox the reference uses for a 4:3 image at `imgsz=320`, so it reproduces the reference and is faster than 320 × 320.

### 2.5 Training or Fine-tuning Procedure

#### YOLO11n-pose: pre-trained, not fine-tuned

Used as is because (i) the 17 COCO keypoints already describe the body well enough to separate the four postures; (ii) our images carry only posture labels, **not keypoint annotations**, so the pose network cannot be fine-tuned with them; (iii) COCO contains people in many poses, scenes and lighting conditions, more varied than anything we could label.

#### Random Forest: trained by the group

| Parameter | Value |
|---|---|
| Dataset | 4 159 images, 4 classes, public + own images |
| Features | 40 |
| Trees / max depth | 100 / 10 |
| Criterion / features per split | Gini / √40 ≈ 6 |
| Other | bootstrap sampling, `class_weight="balanced"`, `random_state=0` |
| Deployed model (`train.py`) | Keypoints from the `.pt` model, stratified **75 % / 25 %** train/validation split (≈ 2 740 training vectors) |
| Reported evaluation (`train_cv.py`) | Keypoints from the NCNN decoder used on the Pi, **session-grouped 5-fold CV** (`GroupKFold(5)`) |

```bash
python collect.py      # capture own labelled images
python train.py        # train the deployed posture_rf.joblib
python train_cv.py     # session-grouped cross-validation (reported accuracy)
SAVE=1 python train_cv.py   # train the final model on all data
python export_rf.py    # posture_rf.joblib -> rf_arrays.npz (NumPy arrays)
python check_rf.py     # compare scikit-learn and NumPy predictions
```

**Export:** `export_rf.py` flattens the 100 trees (36 518 nodes, 18 309 leaves) into five arrays saved in `rf_arrays.npz` (2.3 MB). `rf_numpy.py` walks each tree and averages leaf distributions exactly like scikit-learn's `predict_proba` (116/116 identical labels, max probability difference 2.8 × 10⁻¹⁷; one prediction ≈ 1.07 ms on the Pi).

**Why grouped cross-validation?** Own images are recorded in bursts: consecutive frames are almost identical. A random split would put near-copies in train and test (**data leakage**) and over-estimate accuracy. In `train_cv.py`, own images of a class are sorted by timestamp and a new *session* starts when two consecutive images are > 120 s apart; each public image is its own group. `GroupKFold` never splits a group across folds, so every reported prediction comes from a model that has never seen that recording session. **Only these grouped values are reported.**

**Convergence:** a Random Forest has no gradient-descent loss curve, so training/validation loss curves do not exist for this model. Generalisation is documented by cross-validated accuracy, per-class metrics and the confusion matrix (Section 3). Over-fitting is limited by the depth limit (10) and by averaging 100 bootstrapped trees.

**What the forest learned:** vertical coordinates (knees, shoulders, elbows relative to the hips) carry most of the information (all *y* positions: **55 %**), then the four engineered features (**25 %**: aspect ratio, torso angle, hip–knee height, knee angle); horizontal positions 18 %, visibility flags 2 %.

![Feature importance](docs/results/feature_importance.png)

---

## 3. Results and Evaluation

### 3.1 Quantitative Results

#### 3.1.1 Dataset

| Class | Images | Usable | Usable rate |
|---|---|---|---|
| Bending | 1 051 | 988 | 94 % |
| Lying | 1 030 | 648 | 63 % |
| Sitting | 1 033 | 1 005 | 97 % |
| Standing | 1 045 | 1 032 | 99 % |
| **Total** | **4 159** | **3 673** | **88 %** |

*Lying* is the hardest class for the detector itself (63 % usable): a horizontal body is rarer in COCO and shoulders/hips are often hidden. Among the 3 673 usable images, only 154 are own recordings.

#### 3.1.2 Classification accuracy (session-grouped 5-fold CV)

| Subset | NCNN 320 × 256 (deployed) | NCNN 288 × 224 |
|---|---|---|
| All usable images | **85.0 %** | 85.5 % |
| Own images | 70.1 % | 72.2 % |
| Public images | 85.6 % | 86.0 % |

The difference between the two sizes is within noise; 320 × 256 is kept because it reproduces the laptop reference exactly.

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Bending | 0.90 | 0.79 | 0.84 | 988 |
| Lying | 0.81 | 0.78 | 0.80 | 648 |
| Sitting | 0.80 | 0.89 | 0.84 | 1 005 |
| Standing | 0.88 | 0.92 | 0.90 | 1 032 |
| **Macro average** | **0.85** | **0.84** | **0.84** | 3 673 |

**Confusion matrix** (rows = true, columns = predicted):

| True \ Predicted | bending | lying | sitting | standing |
|---|---|---|---|---|
| **bending** | **777** (78.6 %) | 77 (7.8 %) | 85 (8.6 %) | 49 (5.0 %) |
| **lying** | 44 (6.8 %) | **506** (78.1 %) | 75 (11.6 %) | 23 (3.5 %) |
| **sitting** | 27 (2.7 %) | 35 (3.5 %) | **892** (88.8 %) | 51 (5.1 %) |
| **standing** | 15 (1.5 %) | 3 (0.3 %) | 68 (6.6 %) | **946** (91.7 %) |

Errors concentrate on visually close pairs: 11.6 % of *lying* images are predicted *sitting*; 8.6 % of *bending* images are predicted *sitting*. *Standing* is the easiest class (vertical, fully extended body). *Sitting* has the highest recall (0.89) but the lowest precision (0.80) because it attracts errors from the other classes.

The lower accuracy on **own images (70.1 % vs 85.6 %)** shows a **domain gap**: public images are mostly clean full-body photos, whereas webcam images are indoor, close, often with legs hidden by furniture, and come from few sessions and few people. Thanks to grouped evaluation, this is an honest estimate of performance on a new recording.

#### 3.1.3 Equivalence between the Pi and the laptop

| Script | What is compared | Result |
|---|---|---|
| `compare.py` | Final label, `.pt` on laptop vs NCNN 320 × 256 (149 own images) | **100 %** identical |
| `check_rf.py` | scikit-learn forest vs NumPy forest (116 own images) | 116/116 labels, Δp ≤ 2.8 × 10⁻¹⁷ |
| `compare_multi.py` | Multi-person decoder vs `.pt` reference (100 images): number of people / labels | 100/100 and 100/100 |

#### 3.1.4 Speed on the Raspberry Pi 3B+

| Configuration | Server time | Max FPS (1000/t) | Measured FPS |
|---|---|---|---|
| **320 × 256, 2 threads (adopted)** | **≈ 200 ms** | 5.0 | **4–4.5** |
| 256 × 256, 2 threads | ≈ 170 ms | 5.9 | – |
| 320 × 320, 2 threads | ≈ 330 ms | 3.0 | – |
| 320 × 256, 3 threads | ≈ 270 ms | 3.7 | – |
| 320 × 256, 4 threads | ≈ 240 ms | 4.2 | – |
| 320 × 256, 2 threads, **under-voltage (600 MHz)** | ≈ 350 ms | 2.9 | 2–2.5 |

*Max FPS* is the upper bound from server time alone; measured FPS also includes JPEG encoding, network and decoding.

**Two threads are the fastest:** with 3–4 threads NCNN competes with Flask, the JPEG decoder, LCD writes and the OS for the four cores, and synchronisation overhead exceeds the gain. 320 × 320 has 25 % more pixels than 320 × 256 and is ≈ 65 % slower.

![Server time per configuration](docs/results/server_time.png)

**Resource usage during live operation** (correct power supply, 10 h uptime):

| Resource | Value |
|---|---|
| CPU of `server_multi.py` (`top`, 100 % = 1 core) | 191.7 % (≈ 2 of 4 cores) |
| RAM of `server_multi.py` (RES) | 222 MiB (24.6 %) |
| Total RAM used (`free -m`) | 301 / 904 MiB (603 MiB available, no swap) |
| SoC temperature | 57.5 °C |
| `get_throttled` / ARM clock | `0x80000` / 1 400 MHz |

### 3.2 Qualitative Results

Frames below come from a 54-second live recording (`live_multi.py` connected to the Pi).

**✅ Correct results**

| (a) Lying, 91 % | (b) Raw `unknown`, vote keeps *lying* | (c) Three people, bending 77 % |
|---|---|---|
| ![](docs/results/ok_lying.png) | ![](docs/results/ok_vote.png) | ![](docs/results/ok_multi.png) |

**❌ Failure cases**

| (a) Getting up → *sitting* 62 % | (b) Bending seen as *sitting* 92 % | (c) Overlapping people |
|---|---|---|
| ![](docs/results/fail_transition.png) | ![](docs/results/fail_table.png) | ![](docs/results/fail_overlap.png) |

**When it works well:** whole body visible, person 1.5–4 m from the camera, clearly different postures (lying vs standing), no overlap. The 7-frame vote hides isolated wrong/`unknown` labels. During the recording the overlay shows **3.5–4.5 FPS** and a Pi time of **190–210 ms**, with peaks up to ≈ 285 ms when three people are in view.

**When it fails:**

- **Ambiguous postures:** *bending* vs *sitting* (both fold the hips), especially when the person faces the camera and a table hides the legs; intermediate postures such as *getting up* (the 2-D projection hides depth).
- **Hips not visible** (behind a desk, too close): label `unknown`, counted as "not lying" by the LED.
- **Occlusion between people:** wrong/missing/mixed keypoints; two crossing people can swap track identities, which resets their vote.
- **Transitions:** after a real posture change the label needs ≈ 4 frames (vote majority), i.e. ≈ 1 s at 4 FPS.

### 3.3 Discussion

**Strengths**

- Real multi-person operation with tracking, left-to-right numbering and per-person smoothing.
- A classifier trained by the group that runs on the Pi with **exactly the same results** as on the laptop, using only NumPy.
- Verified deployment: the NCNN input size was chosen so the Pi reproduces the reference.
- Honest, **leakage-free evaluation** (session-grouped cross-validation).
- Three physical outputs (screen, LCD, LED) and three network fallbacks.

**Limitations**

- Accuracy on the group's own recordings is only ≈ 70 %.
- People whose hips are not visible are not classified.
- 4–4.5 FPS is enough for monitoring but not for fast movements: the system detects the *result* of a fall (lying), not the fall motion.
- The camera is on the laptop, so the Pi is not autonomous.
- The Pi is very sensitive to its power supply.

**Causes**

- **Hardware:** CPU-only inference on a 2018 board, ≈ 2–3× slower than a Pi 4.
- **Dataset:** few own sessions and few people → domain gap; the deployed forest was fitted on only 75 % of the data.
- **Features:** hand-crafted 2-D features that require the hips and cannot see depth.
- **Power:** under-voltage reduced the clock from 1 400 to 600 MHz.

---

## 4. Conclusion and Perspectives

**What was implemented.** A complete multi-person posture recognition system in which a Raspberry Pi 3B+ runs YOLO11n-pose (NCNN) and a Random Forest re-implemented in NumPy, with IoU tracking, a 7-frame vote, an I2C LCD and a GPIO LED, fed by a laptop webcam over Ethernet or Wi-Fi.

**Performance achieved.** 85.0 % grouped cross-validated accuracy (70.1 % on own recordings, macro-F1 0.84); ≈ 200 ms of processing per frame on the Pi and 4–4.5 FPS end to end with a correct power supply.

**What we learned about YOLO on a Raspberry Pi**

- On a Pi 3B+, the **input size, the number of threads (2 is best) and the power supply** decide the speed more than the code.
- Converting the model is not enough: the export size and letterbox must match the reference exactly, and this must be verified on real images.
- A light stack (**NCNN + NumPy**) avoids installing PyTorch on a small board.
- Evaluation must be **grouped by recording session**, otherwise accuracy is inflated.

**Perspectives**

| Area | Improvement |
|---|---|
| Dataset | More recordings from independent sessions, people and rooms; retrain the deployed forest on all data (`SAVE=1 python train_cv.py`) |
| Model | INT8 quantisation of the NCNN model; upper-body features for seated people behind a desk; a small temporal model on keypoint sequences to detect the fall motion itself |
| Code | Separate capture, inference and output threads on the Pi to overlap them |
| Hardware | Raspberry Pi 4/5, or an accelerator (Coral Edge TPU, Hailo-8L); a camera attached directly to the Pi for autonomy |
| Application | Audible or network alert (e-mail, MQTT) when somebody has been lying for more than a few seconds; integration in a smart-home / IoT system |

---

## 5. Installation and Quick Start

```bash
git clone https://github.com/zaidhajji/Human-Posture-Recognition-Raspberry-Pi-3.git
cd Human-Posture-Recognition-Raspberry-Pi-3
```

1. **Pi:** follow *Deployment of the application* in [Section 2.3](#deployment-of-the-application) (enable I2C with `sudo raspi-config`).
2. **Start the server on the Pi:** `NT=2 PORT=5000 python server_multi.py`
3. **Client on the laptop:**

```bash
pip install numpy opencv-python requests
URL=http://<PI_IP_ADDRESS>:5000/pose python live_multi.py
```

Replace `<PI_IP_ADDRESS>` with the Pi's address; both devices must be on the same network. Press **Q** to stop. Use an **official 5.1 V / 2.5 A power supply**.

---

## 6. Project Structure

| File | Runs on | Role |
|---|---|---|
| `live_multi.py` | laptop | Webcam client, display of boxes, skeletons and labels |
| `server.py` | Pi | NCNN loading, letterbox, single-person decoding |
| `server_multi.py` | Pi | Multi-person decoding, classification, tracker, vote, LCD, JSON |
| `features.py` | both | 40 posture features from keypoints |
| `rf_numpy.py`, `rf_arrays.npz` | Pi | Random Forest in pure NumPy |
| `led.py` | Pi | LED rule on GPIO17 |
| `collect.py` | laptop | Capture of own labelled images |
| `sort_polar.py` | laptop | Sort of POLAR dataset images into class folders |
| `train.py`, `train_cv.py` | laptop | Training and session-grouped cross-validation |
| `export_rf.py`, `check_rf.py` | laptop | Forest export and equivalence check |
| `compare.py`, `compare_multi.py`, `check_own.py` | laptop | NCNN vs PyTorch reference, usable-image counts |
| `yolo11n-pose_ncnn_model/` | Pi | Exported NCNN model |
| `docs/` | – | Photos, videos, diagrams and result figures |

---

## 7. References

1. J. Redmon, S. Divvala, R. Girshick, A. Farhadi, "You Only Look Once: Unified, Real-Time Object Detection," *Proc. IEEE CVPR*, 2016.
2. G. Jocher, J. Qiu, "Ultralytics YOLO11," 2024 — <https://github.com/ultralytics/ultralytics> · <https://docs.ultralytics.com/tasks/pose/>
3. Tencent, "ncnn: a high-performance neural network inference framework optimized for mobile platforms" — <https://github.com/Tencent/ncnn>
4. T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context," *Proc. ECCV*, 2014.
5. L. Breiman, "Random Forests," *Machine Learning*, 45(1), 5–32, 2001.
6. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *JMLR*, 12, 2825–2830, 2011.
7. Raspberry Pi Ltd, "Raspberry Pi documentation" — <https://www.raspberrypi.com/documentation/>
8. NetworkManager, "nmcli reference manual" — <https://networkmanager.dev/docs/>
9. OpenCV, "Open Source Computer Vision Library" — <https://opencv.org/>
10. Pallets, "Flask documentation" — <https://flask.palletsprojects.com/>
11. gpiozero and RPLCD documentation — <https://gpiozero.readthedocs.io/> · <https://rplcd.readthedocs.io/>

**Dataset:** public posture images (POLAR posture dataset) plus the group's own webcam recordings. The original dataset is not included in this repository.

**Licensing:** YOLO11 is distributed under the AGPL-3.0 license; refer to the Ultralytics documentation for requirements.

---

<p align="center">
  <strong>Real-Time Multi-Person Posture Recognition on Raspberry Pi 3B+</strong><br>
  <i>Higher Institute of Computer Science · Embedded Systems · 2026–2027</i>
</p>
