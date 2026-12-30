<div align="center">

# 🚗 Driver Fatigue and Distraction Detection

**Real-time alerts for closed eyes, yawning and phone use, from a webcam.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7)
![YOLOv8](https://img.shields.io/badge/YOLOv8-111F68)

</div>

## ✨ Features
| Alert | How it is detected |
|---|---|
| 😴 Drowsy | Eye Aspect Ratio (EAR) stays below 0.21 |
| 🥱 Yawning | Mouth Aspect Ratio (MAR) stays above 0.6 |
| 📱 Phone | Object detection finds a cell phone |
| 👤 No face | No face is visible |

## 🧠 How it works
```mermaid
flowchart LR
  A[Webcam] --> B[Face landmarks] --> C[EAR and MAR] --> E[Alert]
  A --> D[Phone detector] --> E
```

## 🚀 Run locally
```bash
conda create -n driver python=3.11 -y
conda activate driver
python -m pip install -r requirements.txt
python detect.py   # press q to quit
```

**Browser version:** run `python -m http.server 8000` and open http://localhost:8000. It uses EfficientDet for phones instead of YOLOv8.

## ⚠️ Limitations
A learning project, not a safety device. It uses pretrained models, and lighting, glasses or camera angle can affect results.
