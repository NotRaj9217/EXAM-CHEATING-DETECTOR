# AI Exam Monitor - Multi-User Edition

A Python-based desktop application that uses computer vision to monitor head orientation and eye gaze for online exam settings. It supports multiple users in the frame and uses MediaPipe Face Landmarker (ML-based) for precise face tracking, calculating suspicion scores based on looking away behavior.

## Features
- **Multi-User Support**: Monitors up to 4 faces simultaneously in group exam scenarios.
- **Real-time Head Pose & Eye Gaze Estimation**: Combines head orientation and iris-based gaze tracking for accurate detection of Left, Right, Center, or Down directions.
- **Suspicion Scoring**: Individual scores per user with persistence-based detection; overall score shows the highest risk.
- **Sleep Detection**: Monitors eye aspect ratio to detect prolonged eye closure.
- **Visual Feedback**:
    - **Green**: Low risk (Normal behavior)
    - **Yellow**: Medium risk (Caution)
    - **Red**: High risk (Suspicious behavior)
    - Individual status panels for each detected face.
- **Audio Alerts**: Beeps when suspicion reaches maximum.
- **Privacy Focused**: No video recording or storage.

## Installation

1.  **Install Python 3.8+**
2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

1.  Run the application:
    ```bash
    python main.py
    ```
2.  Press `q` to quit the application.

## How it Works
The application leverages MediaPipe's machine learning-based Face Landmarker model for robust 2D facial landmark detection. It uses geometric calculations on iris positions relative to eye corners for precise gaze estimation, combined with head pose heuristics for comprehensive monitoring. Suspicion scores are tracked per user with persistence thresholds to reduce false positives, and the system aggregates risks for overall assessment in multi-user environments.
