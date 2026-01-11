import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import time
from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- Configuration & Setup ---
model = tf.keras.models.load_model("elbow_model.h5")
buffer = deque(maxlen=60)

# Workout Parameters
TARGET_REPS = 12
TOTAL_SETS = 3
REST_DURATION = 30  # seconds

# State Variables
rep_counter = 0
set_counter = 1
current_stage = "Down"
feedback = "Ready"
color = (255, 255, 255)
is_resting = False
rest_start_time = 0
prev_angle = 0

base_options = python.BaseOptions(model_asset_path='pose_landmarker_lite.task')
options = vision.PoseLandmarkerOptions(base_options=base_options, running_mode=vision.RunningMode.VIDEO)
detector = vision.PoseLandmarker.create_from_options(options)

def get_pixel_angle(a, b, c, width, height):
    a = np.array([a.x * width, a.y * height])
    b = np.array([b.x * width, b.y * height])
    c = np.array([c.x * width, c.y * height])
    ba, bc = a - b, c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))

cap = cv2.VideoCapture(0)
timestamp = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    h, w, _ = frame.shape
    
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    result = detector.detect_for_video(mp_image, timestamp)
    timestamp += 33

    # --- 1. REST LOGIC ---
    if is_resting:
        elapsed = time.time() - rest_start_time
        remaining = int(REST_DURATION - elapsed)
        if remaining <= 0:
            is_resting = False
            rep_counter = 0
            feedback = "Rest over! Get ready."
        else:
            feedback = f"RESTING: {remaining}s remaining"
            color = (255, 165, 0) # Orange
            cv2.putText(frame, feedback, (w//4, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 4)

    # --- 2. EXERCISE LOGIC ---
    elif result.pose_landmarks:
        lms = result.pose_landmarks[0]
        angle = get_pixel_angle(lms[11], lms[13], lms[15], w, h)
        buffer.append(angle)
        
        # Speed Calculation
        speed = abs(angle - prev_angle)
        prev_angle = angle

        # Heuristic Coaching
        if angle < 50: # Wrist near shoulder
            feedback = "EXTEND YOUR ARM"
            color = (0, 255, 0)
        elif angle > 160: # Arm fully stretched
            feedback = "SQUEEZE YOUR ARM"
            color = (0, 255, 255)
        elif speed > 10:
            feedback = "SLOW DOWN!"
            color = (0, 0, 255)
        elif lms[13].y > (lms[11].y + 0.1): # Elbow dropped
            feedback = "RAISE YOUR ELBOW"
            color = (0, 165, 255)
        else:
            feedback = "Perfect Form!"
            color = (255, 255, 255)

        # Stage/Rep Detection
        if angle < 65 and current_stage == "Down":
            current_stage = "Up"
        if angle > 150 and current_stage == "Up":
            current_stage = "Down"
            rep_counter += 1
            if rep_counter >= TARGET_REPS:
                if set_counter < TOTAL_SETS:
                    is_resting = True
                    rest_start_time = time.time()
                    set_counter += 1
                else:
                    feedback = "WORKOUT COMPLETE!"

        # Visuals
        p1, p2, p3 = (int(lms[11].x*w), int(lms[11].y*h)), (int(lms[13].x*w), int(lms[13].y*h)), (int(lms[15].x*w), int(lms[15].y*h))
        cv2.line(frame, p1, p2, color, 4)
        cv2.line(frame, p2, p3, color, 4)
        cv2.circle(frame, p2, 10, (255, 0, 0), -1)

    # UI Overlay
    cv2.putText(frame, f"SET: {set_counter}/{TOTAL_SETS}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
    cv2.putText(frame, f"REPS: {rep_counter}/{TARGET_REPS}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
    cv2.putText(frame, f"INFO: {feedback}", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Advanced AI Physio Assistant", frame)
    if cv2.waitKey(1) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()