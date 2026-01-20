import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
import os
import time
import winsound

class SuspicionTracker:
    def __init__(self, high_suspicion_threshold=100, decay_rate=0.2, build_up_rate=2.0, persistence_threshold=5.0):
        self.score = 0.0
        self.high_suspicion_threshold = high_suspicion_threshold
        self.decay_rate = decay_rate
        self.build_up_rate = build_up_rate
        self.max_score = 150.0
        
        # Persistence tracking
        self.persistence_threshold = persistence_threshold
        self.last_horizontal_start_time = None
        self.is_currently_horizontal_suspicious = False
        
        # Audio alert cooldown
        self.last_alert_time = 0
        self.alert_cooldown = 2.0 # Seconds between alerts

    def update(self, is_horizontal_deviation, dt):
        # persistence check for horizontal deviations (Left/Right)
        if is_horizontal_deviation:
            if self.last_horizontal_start_time is None:
                self.last_horizontal_start_time = time.time()
            
            elapsed = time.time() - self.last_horizontal_start_time
            if elapsed >= self.persistence_threshold:
                self.is_currently_horizontal_suspicious = True
        else:
            self.last_horizontal_start_time = None
            self.is_currently_horizontal_suspicious = False

        # Update core score
        if self.is_currently_horizontal_suspicious:
            self.score += self.build_up_rate * dt * 10 # Scale up for real-time
        else:
            self.score -= self.decay_rate * dt * 10
        
        self.score = max(0.0, min(self.score, self.max_score))
        
        # Trigger audio alert if bar is full
        if self.score >= self.max_score:
            current_time = time.time()
            if current_time - self.last_alert_time > self.alert_cooldown:
                winsound.Beep(1000, 500) # Frequency 1000Hz, duration 500ms
                self.last_alert_time = current_time

    def get_risk_level(self):
        if self.score < self.high_suspicion_threshold * 0.3:
            return "GREEN", (0, 255, 0)
        elif self.score < self.high_suspicion_threshold * 0.7:
            return "YELLOW", (0, 255, 255)
        else:
            return "RED", (0, 0, 255)

class SleepTracker:
    def __init__(self, sleep_threshold=8.0):
        self.sleep_threshold = sleep_threshold
        self.eyes_closed_start_time = None
        self.is_sleeping = False

    def update(self, eyes_closed):
        if eyes_closed:
            if self.eyes_closed_start_time is None:
                self.eyes_closed_start_time = time.time()
            
            elapsed = time.time() - self.eyes_closed_start_time
            if elapsed >= self.sleep_threshold:
                self.is_sleeping = True
        else:
            self.eyes_closed_start_time = None
            self.is_sleeping = False
        return self.is_sleeping

def calculate_ear(landmarks, eye_indices):
    # Eye Aspect Ratio calculation
    # Vertical distances
    p2_p6 = np.linalg.norm(np.array([landmarks[eye_indices[1]].x, landmarks[eye_indices[1]].y]) - 
                           np.array([landmarks[eye_indices[5]].x, landmarks[eye_indices[5]].y]))
    p3_p5 = np.linalg.norm(np.array([landmarks[eye_indices[2]].x, landmarks[eye_indices[2]].y]) - 
                           np.array([landmarks[eye_indices[4]].x, landmarks[eye_indices[4]].y]))
    # Horizontal distance
    p1_p4 = np.linalg.norm(np.array([landmarks[eye_indices[0]].x, landmarks[eye_indices[0]].y]) - 
                           np.array([landmarks[eye_indices[3]].x, landmarks[eye_indices[3]].y]))
    
    ear = (p2_p6 + p3_p5) / (2.0 * p1_p4 + 1e-6)
    return ear

def get_head_pose_direction(face_landmarks, img_w, img_h):
    # Nose: 1, Left: 234, Right: 454, Top: 10, Bottom: 152
    nose = face_landmarks[1]
    left = face_landmarks[234]
    right = face_landmarks[454]
    top = face_landmarks[10]
    bottom = face_landmarks[152]
    
    # Horizontal
    face_width = (right.x - left.x) * img_w
    face_center_x = ((right.x + left.x) / 2) * img_w
    nose_x = nose.x * img_w
    h_ratio = (nose_x - face_center_x) / (face_width + 1e-6)
    
    # Vertical
    face_height = (bottom.y - top.y) * img_h
    face_center_y = ((bottom.y + top.y) / 2) * img_h
    nose_y = nose.y * img_h
    v_ratio = (nose_y - face_center_y) / (face_height + 1e-6)
    
    direction = "Center"
    h_dev = False
    
    if h_ratio < -0.18: # Sensitivity approx 30 deg
        direction = "Left"
        h_dev = True
    elif h_ratio > 0.18:
        direction = "Right"
        h_dev = True
    elif v_ratio > 0.10: # Looking down
        direction = "Down"

    return direction, h_dev

def get_eye_gaze_direction(face_landmarks, img_w, img_h):
    # Simplified eye gaze using iris relative to eye corners
    # Left eye: corners 33, 133. Iris center 468
    # Right eye: corners 362, 263. Iris center 473
    
    def get_eye_gaze(iris_idx, left_corner_idx, right_corner_idx, top_idx, bottom_idx):
        iris = face_landmarks[iris_idx]
        l_corner = face_landmarks[left_corner_idx]
        r_corner = face_landmarks[right_corner_idx]
        top = face_landmarks[top_idx]
        bot = face_landmarks[bottom_idx]
        
        eye_w = abs(r_corner.x - l_corner.x)
        eye_h = abs(bot.y - top.y)
        
        # Horizontal
        h_center = (l_corner.x + r_corner.x) / 2
        h_ratio = (iris.x - h_center) / (eye_w + 1e-6)
        
        # Vertical
        v_center = (top.y + bot.y) / 2
        v_ratio = (iris.y - v_center) / (eye_h + 1e-6)
        
        return h_ratio, v_ratio

    # Average gaze from both eyes
    l_h, l_v = get_eye_gaze(468, 33, 133, 159, 145)
    r_h, r_v = get_eye_gaze(473, 362, 263, 386, 374)
    
    avg_h = (l_h + r_h) / 2
    avg_v = (l_v + r_v) / 2
    
    gaze = "Center"
    h_dev = False
    
    if avg_h < -0.15:
        gaze = "Left"
        h_dev = True
    elif avg_h > 0.15:
        gaze = "Right"
        h_dev = True
    elif avg_v > 0.20:
        gaze = "Down"
        
    return gaze, h_dev

def download_model():
    model_path = "face_landmarker.task"
    if not os.path.exists(model_path):
        print("Downloading face landmarker model...")
        url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        urllib.request.urlretrieve(url, model_path)
    return model_path

def main():
    model_path = download_model()
    base_options = python.BaseOptions(model_asset_path=model_path)
    max_faces = 4
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        num_faces=max_faces,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    trackers = [SuspicionTracker(persistence_threshold=5.0) for _ in range(max_faces)]
    sleepers = [SleepTracker(sleep_threshold=8.0) for _ in range(max_faces)]

    last_time = time.time()

    # Eye indices for EAR
    L_EYE = [33, 160, 158, 133, 153, 144]
    R_EYE = [362, 385, 387, 263, 373, 380]

    print("Exam Monitor Multi-User Started. Press 'q' to quit.")

    while True:
        success, frame = cap.read()
        if not success: break

        current_time = time.time()
        dt = current_time - last_time
        last_time = current_time

        frame = cv2.flip(frame, 1)
        img_h, img_w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        result = detector.detect(mp_image)

        face_data = []
        overlay = frame.copy()

        for i, landmarks in enumerate(result.face_landmarks):
            if i >= max_faces: break

            # Posture and Gaze
            posture, p_h_dev = get_head_pose_direction(landmarks, img_w, img_h)
            gaze, g_h_dev = get_eye_gaze_direction(landmarks, img_w, img_h)

            # Combined horizontal deviation
            horizontal_dev = p_h_dev or g_h_dev

            # EAR and Sleeping
            l_ear = calculate_ear(landmarks, L_EYE)
            r_ear = calculate_ear(landmarks, R_EYE)
            avg_ear = (l_ear + r_ear) / 2

            is_sleeping = sleepers[i].update(avg_ear < 0.22)  # EAR threshold

            trackers[i].update(horizontal_dev, dt)
            risk_level, risk_color = trackers[i].get_risk_level()

            face_data.append({
                'posture': posture,
                'gaze': gaze,
                'is_sleeping': is_sleeping,
                'horizontal_dev': trackers[i].is_currently_horizontal_suspicious,
                'risk_level': risk_level,
                'risk_color': risk_color,
                'score': trackers[i].score
            })

            # Visualization of landmarks with risk color
            for idx in [1, 234, 454, 468, 473]:  # Nose, cheeks, irises
                pt = landmarks[idx]
                cv2.circle(frame, (int(pt.x * img_w), int(pt.y * img_h)), 3, risk_color, -1)

        # Aggregate overall risk
        if face_data:
            risk_levels = ['GREEN', 'YELLOW', 'RED']
            max_risk_idx = max(range(len(face_data)), key=lambda x: risk_levels.index(face_data[x]['risk_level']))
            overall_risk = face_data[max_risk_idx]['risk_level']
            overall_color = face_data[max_risk_idx]['risk_color']
            overall_score = max(d['score'] for d in face_data)
        else:
            overall_risk = "GREEN"
            overall_color = (0, 255, 0)
            overall_score = 0

        # UI: Status Panels for each face
        panel_w, panel_h = 240, 200  # Increased height for bar
        for i, data in enumerate(face_data):
            panel_x = 10 + i * (panel_w + 10)
            cv2.rectangle(overlay, (panel_x, 70), (panel_x + panel_w, 70 + panel_h), (40, 40, 40), -1)

        # Apply the semi-transparent background boxes
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Draw the text on top of the blended frame (so it stays bright/opaque)
        for i, data in enumerate(face_data):
            panel_x = 10 + i * (panel_w + 10)
            cv2.putText(frame, f"FACE {i+1}", (panel_x + 20, 100), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Posture: {data['posture']}", (panel_x + 20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            cv2.putText(frame, f"Gaze: {data['gaze']}", (panel_x + 20, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            cv2.putText(frame, f"Sleeping: {'YES' if data['is_sleeping'] else 'NO'}", (panel_x + 20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255) if data['is_sleeping'] else (0, 255, 0), 2)
            cv2.putText(frame, f"H-Dev: {'Yes' if data['horizontal_dev'] else 'No'}", (panel_x + 20, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 2)
            cv2.putText(frame, f"Risk: {data['risk_level']}", (panel_x + 20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.5, data['risk_color'], 2)
            
            # Per-face suspicion bar
            bar_x, bar_y = panel_x + 20, 70 + panel_h - 20
            bar_w, bar_h = 200, 10
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
            fill_w = int(bar_w * (data['score'] / trackers[i].max_score))
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), data['risk_color'], -1)
            cv2.putText(frame, f"Face {i+1}:", (bar_x, bar_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 2)

        # Header and Overall Risk
        cv2.rectangle(frame, (0, 0), (img_w, 60), (30, 30, 30), -1)
        cv2.putText(frame, "AI EXAM MONITOR - MULTI USER", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"RISK: {overall_risk}", (img_w - 200, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, overall_color, 2)

        # Credits
        cv2.putText(frame, "Made by - Raj, Ambar, Mayukh, Iman", (20, img_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        cv2.imshow('Exam Monitor', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
