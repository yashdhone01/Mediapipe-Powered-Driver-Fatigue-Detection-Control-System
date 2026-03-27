import numpy as np
import threading
import platform
import pyttsx3

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH_LEFT, MOUTH_RIGHT, MOUTH_TOP, MOUTH_BOT = 78, 308, 13, 14
NOSE, CHIN, FOREHEAD = 1, 152, 10

def get_distance(p1, p2): 
    return np.linalg.norm(p1 - p2)

def extract_pts(landmarks, indices, w, h):
    return [np.array([landmarks[i].x * w, landmarks[i].y * h]) for i in indices]

def compute_ear(eye_indices, landmarks, w, h):
    p = extract_pts(landmarks, eye_indices, w, h)
    h_dist = get_distance(p[0], p[3])
    if h_dist == 0: return 0.0
    return (get_distance(p[1], p[5]) + get_distance(p[2], p[4])) / (2.0 * h_dist)

def get_features(landmarks, img_w, img_h):
    ear = (compute_ear(LEFT_EYE, landmarks, img_w, img_h) + compute_ear(RIGHT_EYE, landmarks, img_w, img_h)) / 2.0
    
    mouth_pts = extract_pts(landmarks, [MOUTH_LEFT, MOUTH_RIGHT, MOUTH_TOP, MOUTH_BOT], img_w, img_h)
    h_dist = get_distance(mouth_pts[0], mouth_pts[1])
    mar = get_distance(mouth_pts[2], mouth_pts[3]) / h_dist if h_dist > 0 else 0.0
    
    face_pts = extract_pts(landmarks, [FOREHEAD, CHIN, NOSE], img_w, img_h)
    nose_chin = get_distance(face_pts[2], face_pts[1])
    ratio = get_distance(face_pts[0], face_pts[2]) / nose_chin if nose_chin > 0 else 1.0
    head_tilt_deg = max(0, (ratio - 1.0) * 40)

    return ear, mar, ratio, head_tilt_deg

def async_beep():
    def beep():
        if platform.system() == "Windows":
            import winsound
            winsound.Beep(1000, 400)
        else:
            print("\a")
    threading.Thread(target=beep, daemon=True).start()

def async_voice(text):
    def speak():
        try:
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print(f"TTS Error: {e}")
    threading.Thread(target=speak, daemon=True).start()
