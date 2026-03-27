import cv2
import mediapipe as mp
import numpy as np
import time
import platform
import threading
from collections import deque
import joblib
import pandas as pd
from datetime import datetime
import json
import psutil
import pyttsx3
from simulation import DrivingSimulator

# --- LOAD CONFIGURATION ---
try:
    with open('config.json', 'r') as f:
        CONFIG = json.load(f)
    print("[\u2714] Loaded config.json successfully.")
except FileNotFoundError:
    print("[!] Warning: config.json not found! Using default configurations.")
    CONFIG = {
        "thresholds": {"ear": 0.22, "mar": 0.5, "head_tilt": 1.6, "movement_high": 12.0, "movement_low": 3.0},
        "timings": {"unconscious_time": 5.0, "state_persist_frames": 5, "alert_cooldown": 5.0},
        "weights": {"eye_closed": 1.5, "yawn": 2.0, "head_tilt": 0.5}
    }

TH = CONFIG["thresholds"]
TM = CONFIG["timings"]
WT = CONFIG["weights"]

# --- MEDIAPIPE SETUP ---
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

from utils import get_features, async_beep, async_voice, NOSE

# --- KPI EVALUATION & TRACKING MODULE ---
class KPIEvaluationModule:
    """Road-Ready telemetry proxy for accuracy, safety, and performance tracking (Zero Blocking Overhead)"""
    def __init__(self):
        self.total_drowsy_triggers = 0
        self.false_alarms = 0
        self.drowsy_start_timestamp = None
        self.mttd_list = []
        
        self.fps_estimate = 30
        self.perclos_buffer = deque(maxlen=60 * self.fps_estimate) 
        self.blink_count = 0
        self.last_ear = 1.0
        self.head_pitch_buffer = deque(maxlen=30)
        self.head_stability_score = 0.0
        
        self.fps = 0.0
        self.frame_count = 0
        self.session_start = time.time()
        self.latency_ms = 0.0
        self.cpu_usage = 0.0
        self.ram_usage = 0.0
        self.last_resource_poll = 0
        self._frame_start_t = time.perf_counter()
        
        self.face_lost_time = None
        self.reacquisition_times = []
        
    def process_frame_start(self):
        self._frame_start_t = time.perf_counter()
        
    def process_frame_end(self):
        self.latency_ms = (time.perf_counter() - self._frame_start_t) * 1000.0
        self.frame_count += 1
        elapsed = time.time() - self.session_start
        if elapsed > 0: self.fps = self.frame_count / elapsed

    def async_poll_sys(self):
        curr_time = time.time()
        if curr_time - self.last_resource_poll > 2.0:
            self.cpu_usage = psutil.cpu_percent(interval=None)
            self.ram_usage = psutil.virtual_memory().percent
            self.last_resource_poll = curr_time

    def update(self, state, prev_state, current_time, ear, is_face_detected, head_tilt_deg, dynamic_ear_th, eyes_closed_start):
        self.async_poll_sys()
        
        if not is_face_detected:
            if self.face_lost_time is None: self.face_lost_time = current_time
        else:
            if self.face_lost_time is not None:
                recovery_t = current_time - self.face_lost_time
                self.reacquisition_times.append(recovery_t)
                self.face_lost_time = None

        if is_face_detected:
            self.perclos_buffer.append(1 if ear < dynamic_ear_th else 0)

            if self.last_ear >= dynamic_ear_th and ear < dynamic_ear_th:
                self.blink_count += 1
            self.last_ear = ear
            
            self.head_pitch_buffer.append(head_tilt_deg)
            if len(self.head_pitch_buffer) >= 3:
                self.head_stability_score = np.var(self.head_pitch_buffer)

            if state == "DROWSY" and prev_state != "DROWSY":
                self.total_drowsy_triggers += 1
                self.drowsy_start_timestamp = current_time
                if eyes_closed_start:
                    self.mttd_list.append(current_time - eyes_closed_start)

            if prev_state == "DROWSY" and state == "ALERT":
                if self.drowsy_start_timestamp and (current_time - self.drowsy_start_timestamp) < 1.5:
                    self.false_alarms += 1

    def output_kpi_summary(self):
        elapsed_min = (time.time() - self.session_start) / 60.0
        safe_min = elapsed_min if elapsed_min > 0 else 1.0
        avg_mttd = np.mean(self.mttd_list) if self.mttd_list else 0.0
        avg_reacq = np.mean(self.reacquisition_times) if self.reacquisition_times else 0.0
        perclos_pct = (sum(self.perclos_buffer) / len(self.perclos_buffer) * 100) if self.perclos_buffer else 0.0
        blink_rate = self.blink_count / safe_min

        print("\n" + "="*50)
        print("          \U0001F6E1\uFE0F ROAD-READY SYSTEM KPI SUMMARY")
        print("="*50)
        print(" [1] DETECTION ACCURACY")
        print(f"     > FDR (False Alarms):  {self.false_alarms} triggers")
        print(f"     > MTTD (Avg Delay):    {avg_mttd:.2f} seconds")
        print(" [2] BEHAVIORAL METRICS")
        print(f"     > PERCLOS (% Close):   {perclos_pct:.1f}%")
        print(f"     > Avg Blink Rate:      {blink_rate:.1f} BPM")
        print(" [3] SYSTEM PERFORMANCE")
        print(f"     > Target Stability:    {self.fps:.1f} FPS")
        print(f"     > Operating Latency:   {self.latency_ms:.1f} ms")
        print(" [4] ROBUSTNESS")
        print(f"     > Recovery Readhesion: {avg_reacq:.2f} seconds")
        print("="*50 + "\n")

# --- ANALYTICS ENGINE TRACKER ---
class SessionAnalytics:
    def __init__(self):
        self.start_time = time.time()
        self.total_alert = 0.0
        self.total_drowsy = 0.0
        self.total_unconscious = 0.0
        self.total_distracted = 0.0
        self.num_alerts = 0
        self.max_fatigue = 0.0
        self.last_update = time.time()

    def update(self, current_state, fatigue_score):
        now = time.time()
        dt = now - self.last_update
        if current_state == "ALERT": self.total_alert += dt
        elif current_state == "DROWSY": self.total_drowsy += dt
        elif current_state == "UNCONSCIOUS": self.total_unconscious += dt
        elif current_state == "DISTRACTED": self.total_distracted += dt
            
        if fatigue_score > self.max_fatigue: self.max_fatigue = fatigue_score
        self.last_update = now

    def print_summary(self):
        total_time = time.time() - self.start_time
        safe_total = total_time if total_time > 0 else 1
        
        print("\n" + "="*50)
        print("          \U0001F4CA STANDARD SESSION ANALYTICS")
        print("="*50)
        print(f" Total Session Time: {total_time:.1f} sec")
        print(f" Time ALERT:         {self.total_alert:.1f} sec ({(self.total_alert/safe_total)*100:.1f}%)")
        print(f" Time DROWSY:        {self.total_drowsy:.1f} sec ({(self.total_drowsy/safe_total)*100:.1f}%)")
        print(f" Time DISTRACTED:    {self.total_distracted:.1f} sec ({(self.total_distracted/safe_total)*100:.1f}%)")
        print(f" Time UNCONSCIOUS:   {self.total_unconscious:.1f} sec ({(self.total_unconscious/safe_total)*100:.1f}%)")
        print(f" Total Alerts Triggered: {self.num_alerts}")
        print(f" Maximum Fatigue Score:  {self.max_fatigue:.1f}")
        print("="*50)

# --- HYBRID PRODUCTION MANAGER ---
class HybridDriverSystem:
    def __init__(self):
        self.final_state = "ALERT"
        self.prev_state = "ALERT"
        
        self.analytics = SessionAnalytics()
        self.kpi = KPIEvaluationModule()
        
        try:
            self.model = joblib.load("model.pkl")
            print("[\u2714] ML Model locked: 'model.pkl'")
        except FileNotFoundError:
            print("[X] ERROR: model.pkl not found!")
            self.model = None

        self.eyes_closed_start = None
        self.head_down_start = None
        self.min_movement_start = None

        self.nose_history = deque(maxlen=5) 
        
        # Extended smoothing history arrays
        self.state_history = deque(maxlen=20) 
        self.raw_ear_buffer = deque(maxlen=5) 
        self.unconscious_streak = 0
        self.drowsy_timestamps = []
        
        # Prototype Override Mode Mapping
        self.debug_override = None
        
        self.last_ml_state = "ALERT"
        self.ml_state_change_time = 0.0
        
        self.drowsy_stage = 0
        self.unc_stage = 0
        self.drowsy_start_time = None
        self.last_audio_time = 0.0
        
        self.eye_time = 0.0
        self.no_move_time = 0.0
        self.fatigue_score = 0.0
        self.max_fatigue = 100.0
        self.prev_head_tilt = 0.0
        
        self.confidence = 100.0
        self.movement_status = "MEDIUM"
        self.last_alert_time = 0
        self.take_trigger_screenshot = False
        
        # UI Telemetry variables
        self.last_raw_ear = 0.0
        self.last_raw_mar = 0.0
        self.last_raw_tilt = 0.0

        # Action Layer specific timings
        self.unconscious_start_time = None
        self.emergency_alert_sent = False
        self.api_notification_cooldown = 0
        self.emergency_start_time = None
        self.emergency_audio_played = False
        
        # Adaptive Personalization Calibration variables
        self.calibrating = True
        self.calibration_start_time = None
        self.calibration_duration = 5.0
        self.calib_ear = []
        self.calib_mar = []
        self.calib_head = []
        
        self.dynamic_ear_th = TH["ear"]
        self.dynamic_mar_th = TH["mar"]
        self.dynamic_head_th = TH["head_tilt"]
        
        self.timeline = deque(maxlen=30)
        self.show_kpi_hud = False # Toggled via 'k' key
        self.is_night_vision = False # For UI overlay notification

    def log_event(self):
        import os
        if not os.path.exists("incidents"):
            os.makedirs("incidents")
            
        csv_file = "incidents/events_log.csv"
        write_header = not os.path.exists(csv_file)
        
        ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(csv_file, "a") as f:
            if write_header:
                f.write("timestamp,state,EAR,MAR,head_tilt\n")
            f.write(f"{ts_str},{self.final_state},{self.last_raw_ear:.3f},{self.last_raw_mar:.3f},{self.last_raw_tilt:.1f}\n")

    def process_logic(self, raw_ear, mar, ratio, head_tilt_deg, nose_pos, current_time, is_face_detected):
        self.kpi.process_frame_start()
        
        # Update raw readout variables immediately for UI transparency
        self.last_raw_ear = raw_ear
        self.last_raw_mar = mar
        self.last_raw_tilt = head_tilt_deg
        
        if not is_face_detected:
            self.eyes_closed_start = None
            self.head_down_start = None
            self.kpi.update(self.final_state, self.prev_state, current_time, raw_ear, False, 0.0, self.dynamic_ear_th, self.eyes_closed_start)
            self.kpi.process_frame_end()
            return
            
        # --- TASK 3: DROWSINESS WARNING (ANTI-SPAM LOGIC) ---
        # Purge old drowsy events older than 100 seconds gracefully scaling safe logic continuously mapped natively
        self.drowsy_timestamps = [t for t in self.drowsy_timestamps if current_time - t <= 100.0]
        
        # [Edge] Smart Eye Geometry Jitter smoothing
        self.raw_ear_buffer.append(raw_ear)
        ear = np.mean(self.raw_ear_buffer)
            
        # --- ADAPTIVE CALIBRATION PHASE ---
        if self.calibrating:
            if not self.calibration_start_time:
                self.calibration_start_time = current_time
                
            if current_time - self.calibration_start_time < self.calibration_duration:
                self.calib_ear.append(ear)
                self.calib_mar.append(mar)
                self.calib_head.append(ratio)
                
                self.final_state = "ALERT" 
                self.nose_history.append(nose_pos) 
                self.kpi.update(self.final_state, self.prev_state, current_time, ear, True, head_tilt_deg, self.dynamic_ear_th, self.eyes_closed_start)
                self.kpi.process_frame_end()
                return 
            else:
                self.calibrating = False
                if len(self.calib_ear) > 15:
                    baseline_ear = np.mean(self.calib_ear)
                    baseline_mar = np.mean(self.calib_mar)
                    baseline_head = np.mean(self.calib_head)
                    
                    self.dynamic_ear_th = max(0.12, baseline_ear - 0.08) # Smart threshold mapping
                    self.dynamic_mar_th = baseline_mar + 0.3
                    self.dynamic_head_th = baseline_head + 0.4
                    
                    CONFIG["last_baseline_ear"] = baseline_ear
                    with open('config.json', 'w') as f:
                        json.dump(CONFIG, f, indent=4)
                        
                    print(f"[\u2714] Calibration Core Completed: Base EAR={baseline_ear:.2f}")
                else:
                    print("[!] Insufficient frames parsed via bootup. Reverting thresholds.")

        head_down = ratio > self.dynamic_head_th

        # --- TRACKER BLOCKS ---
        if "DROWSY" in self.final_state or "UNCONSCIOUS" in self.final_state:
             # Fast recovery drop tolerance padding (Sunglasses safety harbor bypass logic mapping natively)
             margin = self.dynamic_ear_th + 0.02
        else: margin = self.dynamic_ear_th

        if ear < margin:
            if not getattr(self, "eyes_closed_start", None): self.eyes_closed_start = current_time
            self.eyes_open_start = None
        else:
            self.eyes_closed_start = None
            if not getattr(self, "eyes_open_start", None): self.eyes_open_start = current_time
            
        self.eye_time = current_time - self.eyes_closed_start if hasattr(self, "eyes_closed_start") and self.eyes_closed_start else 0.0
        time_eyes_open = current_time - self.eyes_open_start if hasattr(self, "eyes_open_start") and self.eyes_open_start else 0.0
        eyes_open_consistently = time_eyes_open > 2.0

        if head_down:
            if not self.head_down_start: self.head_down_start = current_time
        else:
            self.head_down_start = None
        head_time = current_time - self.head_down_start if self.head_down_start else 0.0

        self.nose_history.append(nose_pos)
        minimal_movement = False
        if len(self.nose_history) >= 3:
            xs = [p[0] for p in self.nose_history]
            ys = [p[1] for p in self.nose_history]
            variance = np.var(xs) + np.var(ys)
            
            if variance > TH["movement_high"]: self.movement_status = "HIGH"
            elif variance < TH["movement_low"]: self.movement_status = "LOW"
            else: self.movement_status = "MEDIUM"
            minimal_movement = (self.movement_status == "LOW")

        if minimal_movement:
            if not self.min_movement_start: self.min_movement_start = current_time
        else:
            self.min_movement_start = None
        self.no_move_time = current_time - self.min_movement_start if self.min_movement_start else 0.0

        # --- PREDICTION BASE STATE ---
        if self.model:
            features_df = pd.DataFrame(
                [[ear, mar, head_tilt_deg, self.eye_time, self.no_move_time]], 
                columns=['EAR', 'mouth_ratio', 'head_tilt', 'eye_closure_time', 'no_movement_time']
            )
            ml_pred = self.model.predict(features_df)[0]
            probs = self.model.predict_proba(features_df)[0]
            class_idx = list(self.model.classes_).index(ml_pred)
            self.confidence = probs[class_idx] * 100
            
            if ml_pred == "unconscious": raw_ml = "UNCONSCIOUS"
            elif ml_pred == "drowsy": raw_ml = "DROWSY"
            else: raw_ml = "ALERT"
        else:
            raw_ml = "ALERT"

        # --- FATIGUE ACCUMULATOR MATH ENGINE (LEAKY BUCKET) ---
        # Task 1 - Passive Leak
        self.fatigue_score -= 0.1
        
        # Task 3 - Grace Period on ML Shift
        if raw_ml != self.last_ml_state:
             self.last_ml_state = raw_ml
             self.ml_state_change_time = current_time
             
        in_grace_period = (current_time - self.ml_state_change_time) < 2.0
        
        # Task 4 & 2 - Increments and Escalation
        if not in_grace_period:
            if self.fatigue_score < 30.0: multiplier = 0.5
            elif self.fatigue_score < 70.0: multiplier = 1.0
            else: multiplier = 1.5

            if raw_ml == "UNCONSCIOUS": self.fatigue_score += (1.5 * multiplier)
            elif raw_ml == "DROWSY": self.fatigue_score += (0.8 * multiplier)

            if ear < self.dynamic_ear_th - 0.05: 
                self.fatigue_score += (2.0 * multiplier) # Microsleep (Very low EAR)
            if mar > self.dynamic_mar_th: 
                self.fatigue_score += (0.5 * multiplier) # Yawning
        
        delta_tilt = abs(head_tilt_deg - getattr(self, "prev_head_tilt", head_tilt_deg))
        movement_high = delta_tilt > 5.0
        
        # Task 2 - Movement-Based Recovery (CRITICAL)
        if movement_high or eyes_open_consistently:
            self.fatigue_score -= 8.0 # Strong recovery per frame bridging down physics back to zero quickly
            
        self.prev_head_tilt = head_tilt_deg
        
        # Clamp Score
        self.fatigue_score = max(0.0, min(self.fatigue_score, 100.0))
        
        # Task 4 & 5 - Escalation Buffer and Slow Escalation
        if self.fatigue_score > 85.0:
            if not getattr(self, "high_fatigue_start", None): self.high_fatigue_start = current_time
        else:
            self.high_fatigue_start = None
            
        hf_start = getattr(self, "high_fatigue_start", None)
        sustained_condition = (current_time - hf_start) > 2.5 if hf_start is not None else False
        
        # Task 1 & 2 - Safe Emergency Override Logic
        hard_eye_closure = ear < max(0.12, self.dynamic_ear_th - 0.04)
        override_condition = (self.eye_time > 2.0) and (self.movement_status == "LOW") and hard_eye_closure and head_down
        
        if override_condition:
            self.fatigue_score = 100.0
            # Force the sustained condition to evaluate True instantly for safe organic fallbacks
            if not getattr(self, "high_fatigue_start", None): self.high_fatigue_start = current_time - 3.0
            
        # Task 6 - Final Decision Order
        
        # Lock EMERGENCY STATE for minimum 5 seconds to ensure SOS sequences finish
        if getattr(self, "final_state", "") == "EMERGENCY" and (current_time - getattr(self, "emergency_start_time", current_time) < 5.0):
            self.final_state = "EMERGENCY"
        elif override_condition:
            self.final_state = "UNCONSCIOUS"
        elif self.fatigue_score > 85.0 and sustained_condition:
            self.final_state = "UNCONSCIOUS"
        elif self.fatigue_score > 50.0:
            self.final_state = "DROWSY"
        else:
            self.final_state = "ALERT"

        # --- NATIVE DEBUG OVERRIDE INJECTION HOOK ---
        if self.debug_override:
            self.final_state = self.debug_override
            if self.debug_override == "UNCONSCIOUS": 
                self.fatigue_score = 100.0
            elif self.debug_override == "DROWSY":
                self.fatigue_score = 45.0
                
        # Task 7: Debug Logging Override Matrix
        if self.kpi.frame_count % 10 == 0: 
            print(f"Override: {override_condition} | EAR_Duration: {self.eye_time:.1f}s | Movement: {self.movement_status} | Score: {self.fatigue_score:.1f} | State: {self.final_state}")

        # --- MULTI-STAGE ESCALATION ACTION LAYER ---
        if self.final_state == "ALERT" or self.final_state == "DISTRACTED":
            self.unconscious_start_time = None
            self.drowsy_start_time = None
            self.emergency_start_time = None
            self.emergency_alert_sent = False
            self.unc_stage = 0
            self.drowsy_stage = 0
            # Task 3: Reset flags
            self.d1_played = False
            self.d2_played = False
            self.u1_played = False
            self.u2_played = False
            self.u3_played = False
            self.emergency_audio_played = False
            
        elif self.final_state == "DROWSY":
            self.unconscious_start_time = None
            self.unc_stage = 0
            self.u1_played = False
            self.u2_played = False
            self.u3_played = False
            
            if getattr(self, "drowsy_start_time", None) is None:
                self.drowsy_start_time = current_time
                self.drowsy_stage = 1
                
            drowsy_elapsed = current_time - self.drowsy_start_time
            audio_cooldown_ok = (current_time - getattr(self, "last_audio_time", 0.0)) > 2.0
            
            if drowsy_elapsed < 10.0:
                self.drowsy_stage = 1
            elif drowsy_elapsed < 30.0:
                self.drowsy_stage = 2
                if not getattr(self, "d1_played", False) and audio_cooldown_ok:
                    print("[AUDIO] Entering Stage: DROWSY_STAGE_2 \u2192 playing audio 'Consider a coffee break'")
                    async_beep()
                    async_voice("Consider a coffee break")
                    self.last_audio_time = current_time
                    self.d1_played = True
            else:
                self.drowsy_stage = 3
                if not getattr(self, "d2_played", False) and audio_cooldown_ok:
                    print("[AUDIO] Entering Stage: DROWSY_STAGE_3 \u2192 playing audio 'Please take a halt'")
                    async_beep()
                    async_voice("Please take a halt")
                    self.last_audio_time = current_time
                    self.d2_played = True
                    
        elif self.final_state == "UNCONSCIOUS":
            self.drowsy_start_time = None
            self.drowsy_stage = 0
            self.d1_played = False
            self.d2_played = False
            
            if getattr(self, "unconscious_start_time", None) is None:
                self.unconscious_start_time = current_time
                self.unc_stage = 1
                
            unc_elapsed = current_time - self.unconscious_start_time
            audio_cooldown_ok = (current_time - getattr(self, "last_audio_time", 0.0)) > 2.0
            
            if unc_elapsed < 3.0:
                self.unc_stage = 1
                # Task 4: Soft Entry (Anti-Annoyance) - Visual warning only for first 3 seconds
                pass
            elif unc_elapsed < 15.0:
                self.unc_stage = 1
                if not getattr(self, "u1_played", False) and audio_cooldown_ok:
                    print("[AUDIO] Entering Stage: UNCONSCIOUS_STAGE_1 \u2192 playing audio 'Are you awake?'")
                    async_beep()
                    async_voice("Are you awake?")
                    self.last_audio_time = current_time
                    self.u1_played = True
            elif unc_elapsed < 25.0:
                self.unc_stage = 2
                if not getattr(self, "u2_played", False) and audio_cooldown_ok:
                    print("[AUDIO] Entering Stage: UNCONSCIOUS_STAGE_2 \u2192 playing sequence")
                    async_beep()
                    async_voice("Please hold the steering wheel. Wake up!")
                    self.last_audio_time = current_time
                    self.u2_played = True
            elif unc_elapsed < 30.0:
                self.unc_stage = 3
                if not getattr(self, "u3_played", False) and audio_cooldown_ok:
                    print("[AUDIO] Entering Stage: UNCONSCIOUS_STAGE_3 \u2192 activating horn")
                    import winsound
                    import threading
                    threading.Thread(target=lambda: winsound.Beep(800, 1000), daemon=True).start()
                    self.last_audio_time = current_time
                    self.u3_played = True
            else:
                # Transition smoothly into final locked stage!
                self.final_state = "EMERGENCY"
                self.emergency_start_time = current_time

        elif self.final_state == "EMERGENCY":
            if getattr(self, "emergency_start_time", None) is None:
                self.emergency_start_time = current_time

            if not getattr(self, "emergency_audio_played", False):
                print("[AUDIO] Entering EMERGENCY stage \u2192 Playing emergency audio sequence")
                def trigger_emergency_audio_sequence():
                    async_voice("Calling emergency services")
                    import time
                    time.sleep(2.5) # Non-blocking sequence delay mapping exactly to Task 2 constraints
                    async_voice("Help is on the way")
                
                import threading
                threading.Thread(target=trigger_emergency_audio_sequence, daemon=True).start()
                self.emergency_audio_played = True

            if not self.emergency_alert_sent:
                print("\n[!!! DANGER !!!] [EXT-API] SOS ALERT TRIGGERED - Placeholder for Telegram/Email API.")
                self.emergency_alert_sent = True
                import winsound
                import threading
                threading.Thread(target=lambda: winsound.Beep(2000, 1500), daemon=True).start()

        if self.final_state != self.prev_state:
            if self.final_state in ["DROWSY", "UNCONSCIOUS"]:
                if self.final_state == "DROWSY":
                    self.drowsy_timestamps.append(current_time) 
                
                if current_time - self.last_alert_time > TM["alert_cooldown"]:
                    self.take_trigger_screenshot = True
                    self.analytics.num_alerts += 1
                    self.log_event()
                    
                    self.last_alert_time = current_time

        self.analytics.update(self.final_state, self.fatigue_score)
        self.timeline.append(self.final_state)
        self.kpi.update(self.final_state, self.prev_state, current_time, ear, True, head_tilt_deg, self.dynamic_ear_th, self.eyes_closed_start)
        self.prev_state = self.final_state
        
        self.kpi.process_frame_end()

# --- PRODUCTION RENDERER ---
def draw_hud(frame, monitor, bbox, img_w, img_h, current_time, simulated_dimming):
    
    ambient = frame.copy() # Base mask overlay copy explicitly capturing pure image frames securely
    flash_bg = False
    
    if simulated_dimming:
        cv2.putText(frame, "EXPERIMENTAL: LIGHTING SIMULATION (DIMMED)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    
    if monitor.is_night_vision:
        cv2.rectangle(frame, (10, img_h-75), (250, img_h-60), (0, 0, 0), -1)
        cv2.putText(frame, "[CLAHE Night Vision Active]", (15, img_h - 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 250, 0), 1)
        
    final_state = monitor.final_state
    
    if monitor.calibrating:
        color = (255, 255, 255)
        txt = "CALIBRATING... PLEASE WAIT"
    elif final_state == "ALERT":
        color = (0, 255, 0)
        txt = "ALERT (STABLE)"
        cv2.rectangle(ambient, (0, 0), (img_w, img_h), (0, 255, 0), -1)
        frame = cv2.addWeighted(ambient, 0.05, frame, 0.95, 0)
    elif final_state == "DISTRACTED":
        color = (0, 165, 255) 
        txt = "DISTRACTED (EYES OFF ROAD)"
    elif final_state == "DROWSY":
        color = (0, 255, 255) 
        txt = "DROWSY (MED RISK)"
        cv2.rectangle(ambient, (0, 0), (img_w, img_h), (0, 255, 255), -1)
        frame = cv2.addWeighted(ambient, 0.2, frame, 0.8, 0)
        d_stage = getattr(monitor, 'drowsy_stage', 0)
        d_elapsed = current_time - getattr(monitor, 'drowsy_start_time', current_time) if getattr(monitor, 'drowsy_start_time', None) else 0.0
        msg = f"[STAGE {d_stage} - {d_elapsed:.1f}s]"
        cv2.putText(frame, msg, (img_w - 200, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    elif final_state == "UNCONSCIOUS":
        color = (0, 0, 255) if int(current_time * 6) % 2 == 0 else (200, 200, 255)
        txt = "UNCONSCIOUS (!)"
        flash_bg = True if color == (0, 0, 255) else False
        u_stage = getattr(monitor, 'unc_stage', 0)
        u_elapsed = current_time - getattr(monitor, 'unconscious_start_time', current_time) if getattr(monitor, 'unconscious_start_time', None) else 0.0
        msg = f"[STAGE {u_stage} - {u_elapsed:.1f}s]"
        cv2.putText(frame, msg, (img_w - 200, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if monitor.emergency_alert_sent:
            cv2.putText(frame, "SOS ALERT TRIGGERED", (int(img_w/2)-200, int(img_h/2)), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0,0,255), 2)
            
    elif final_state == "EMERGENCY":
        color = (0, 0, 255) if int(current_time * 10) % 2 == 0 else (255, 255, 255)
        txt = "EMERGENCY: SYSTEM LOCKED"
        flash_bg = True
        cv2.putText(frame, "DOORS UNLOCKED. HELP IS ON THE WAY.", (int(img_w/2)-300, int(img_h/2)), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0,255,255), 2)
        if monitor.emergency_alert_sent:
            cv2.putText(frame, "SOS ALERT TRIGGERED", (int(img_w/2)-200, int(img_h/2) + 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0,0,255), 2)


    # --- UI BORDER MATRIX ---
    if flash_bg:
        cv2.rectangle(frame, (0, 0), (img_w, img_h), (0, 0, 255), 10)
        cv2.rectangle(ambient, (0, 0), (img_w, img_h), (0, 0, 255), -1)
        frame = cv2.addWeighted(ambient, 0.35, frame, 0.65, 0)
    elif final_state == "ALERT":
        cv2.rectangle(frame, (0, 0), (img_w, img_h), (0, 255, 0), 6) # Digital Cockpit Solid Green Outline
    elif final_state == "DROWSY" or final_state == "DISTRACTED":
        cv2.rectangle(frame, (0, 0), (img_w, img_h), (0, 255, 255), 6) # Digital Cockpit Solid Yellow Outline
        
    if bbox:
        x, y, w, h = bbox
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)

    # Core Panel Window
    panel = frame.copy()
    cv2.rectangle(panel, (10, 30), (460, 230), (0, 0, 0), -1)
    frame = cv2.addWeighted(panel, 0.7, frame, 0.3, 0)

    # Large Status Line
    cv2.putText(frame, txt, (20, 70), cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2)
    
    # Divider metrics
    cv2.putText(frame, f"Fatigue Score: {monitor.fatigue_score:.1f}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, f"ML Confidence: {monitor.confidence:.1f}%", (240, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 255), 1)
    cv2.putText(frame, f"Movement Stability: {monitor.movement_status}", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
    
    calib_str = f"Evaluating user..." if monitor.calibrating else f"Baseline EAR: {monitor.dynamic_ear_th + 0.08:.2f}"
    cv2.putText(frame, calib_str, (240, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1)

    # ========================== FATIGUE PROGRESS BAR LAYER ==========================
    bar_w = 400
    bar_h = 20
    px = 20
    py = 185
    
    cv2.putText(frame, "Accumulator", (px, py - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.rectangle(frame, (px, py), (px + bar_w, py + bar_h), (50, 50, 50), -1)
    
    fill_w = int((monitor.fatigue_score / 100.0) * bar_w)
    fill_w = max(0, min(bar_w, fill_w))
    
    if monitor.fatigue_score < 35.0: bar_col = (0, 255, 0)
    elif monitor.fatigue_score < 70.0: bar_col = (0, 255, 255)
    else: bar_col = (0, 0, 255)
    
    cv2.rectangle(frame, (px, py), (px + fill_w, py + bar_h), bar_col, -1)
    cv2.rectangle(frame, (px, py), (px + bar_w, py + bar_h), (120, 120, 120), 2)
    
    cv2.putText(frame, f"{monitor.fatigue_score:.1f}/100", (px + bar_w + 10, py + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, bar_col, 2)

    # ========================== NATIVE SYSTEM TRANSPARENCY ==========================
    sys_x = img_w - 140
    cv2.rectangle(frame, (sys_x - 10, 20), (img_w - 10, 110), (20, 20, 20), -1)
    cv2.putText(frame, f"EAR:  {monitor.last_raw_ear:.2f}", (sys_x, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"MAR:  {monitor.last_raw_mar:.2f}", (sys_x, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"TILT: {monitor.last_raw_tilt:.1f}", (sys_x, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # ========================== KPI HUD TOGGLE ==========================
    if monitor.show_kpi_hud:
        kpi_overlay = frame.copy()
        panel_w = 260
        cv2.rectangle(kpi_overlay, (img_w - panel_w - 10, 130), (img_w - 10, 360), (30, 30, 30), -1)
        frame = cv2.addWeighted(kpi_overlay, 0.85, frame, 0.15, 0)
        
        px = img_w - panel_w
        cv2.putText(frame, "[ KPI TELEMETRY ]", (px, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Sys FPS:  {monitor.kpi.fps:.1f}", (px, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(frame, f"Latency:  {monitor.kpi.latency_ms:.1f} ms", (px, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        perclos_pct = (sum(monitor.kpi.perclos_buffer) / len(monitor.kpi.perclos_buffer) * 100) if monitor.kpi.perclos_buffer else 0.0
        elapsed_min = (time.time() - monitor.kpi.session_start) / 60.0
        safe_min = elapsed_min if elapsed_min > 0 else 1.0
        blink_rate = monitor.kpi.blink_count / safe_min
        
        cv2.putText(frame, f"PERCLOS:  {perclos_pct:.1f}% raw", (px, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(frame, f"Blink BPM: {blink_rate:.1f}", (px, 255), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(frame, f"Head Stab: {monitor.kpi.head_stability_score:.2f}", (px, 275), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        cv2.putText(frame, f"CPU Load: {monitor.kpi.cpu_usage}%", (px, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        cv2.putText(frame, f"RAM Load: {monitor.kpi.ram_usage}%", (px, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        
        avg_mttd = np.mean(monitor.kpi.mttd_list) if monitor.kpi.mttd_list else 0.0
        cv2.putText(frame, f"Avg MTTD: {avg_mttd:.2f} s", (px, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 255), 1)
        
    # ========================== TIMELINE ==============================
    if len(monitor.timeline) > 0:
        cv2.putText(frame, "Timeline: " + " ".join([s[0] for s in monitor.timeline]), (10, img_h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

    block_w = 12
    block_h = 10
    start_x = 10
    start_y = img_h - 35
    for i, st in enumerate(monitor.timeline):
        c = (0, 255, 0) if st == "ALERT" else (0, 255, 255) if st == "DROWSY" else (0, 0, 255) if st == "UNCONSCIOUS" else (0, 165, 255)
        cv2.rectangle(frame, (start_x + i * (block_w + 2), start_y), (start_x + i * (block_w + 2) + block_w, start_y + block_h), c, -1) 
    
    return frame

# --- EXECUTABLE LOOP ---
def main():
    cap = cv2.VideoCapture(0)
    monitor = HybridDriverSystem()
    sim = DrivingSimulator()
    show_landmarks = True # Enabled natively to exhibit dynamic mesh logic rendering
    simulate_dimming = False
    
    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:
        
        try:
            while cap.isOpened():
                success, frame = cap.read()
                if not success: continue

                frame = cv2.flip(frame, 1) 
                
                # Robustness Simulation Toggle
                if simulate_dimming:
                    frame = cv2.convertScaleAbs(frame, alpha=0.35, beta=0)

                # --- NIGHT-VISION CLAHE ROBUSTNESS LAYER ---
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                avg_brightness = np.mean(gray)
                
                monitor.is_night_vision = False
                if avg_brightness < 70: 
                    monitor.is_night_vision = True
                    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                    l, a, b = cv2.split(lab)
                    cl = clahe.apply(l)
                    limg = cv2.merge((cl,a,b))
                    frame = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
                
                raw_frame_capture = frame.copy() 
                img_h, img_w, _ = frame.shape
                current_time = time.time()
                
                frame.flags.writeable = False
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(frame_rgb)
                frame.flags.writeable = True

                if results.multi_face_landmarks:
                    for face_landmarks in results.multi_face_landmarks:
                        ear, mar, ratio, head_tilt_deg = get_features(face_landmarks.landmark, img_w, img_h)
                        nose_pos = (int(face_landmarks.landmark[NOSE].x * img_w), int(face_landmarks.landmark[NOSE].y * img_h))

                        monitor.process_logic(ear, mar, ratio, head_tilt_deg, nose_pos, current_time, is_face_detected=True)

                        x_coords = [int(l.x * img_w) for l in face_landmarks.landmark]
                        y_coords = [int(l.y * img_h) for l in face_landmarks.landmark]
                        bbox = (min(x_coords), min(y_coords), max(x_coords)-min(x_coords), max(y_coords)-min(y_coords))

                        if monitor.take_trigger_screenshot:
                            # Explicit Smart SOS System Hook mapped flawlessly representing Native Fallback Incident Engine limits securely
                            import os
                            if not os.path.exists("incidents"):
                                os.makedirs("incidents")
                            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                            filename = f"incidents/event_{ts}_{monitor.final_state}.jpg"
                            cv2.imwrite(filename, raw_frame_capture)
                            monitor.take_trigger_screenshot = False

                        frame = draw_hud(frame, monitor, bbox, img_w, img_h, current_time, simulate_dimming)

                        if show_landmarks:
                            # Explict dynamic mesh color injection mirroring telemetry states
                            if monitor.final_state == "ALERT": mesh_color = (255, 0, 0) # Blue (BGR format natively rendered)
                            elif monitor.final_state == "UNCONSCIOUS": mesh_color = (0, 0, 255) # Red
                            else: mesh_color = (0, 165, 255) # Orange logic (Drowsy / Distracted)
                            
                            custom_spec = mp_drawing.DrawingSpec(color=mesh_color, thickness=1, circle_radius=1)
                            
                            mp_drawing.draw_landmarks(
                                image=frame,
                                landmark_list=face_landmarks,
                                connections=mp_face_mesh.FACEMESH_TESSELATION,
                                connection_drawing_spec=custom_spec
                            )
                else:
                    cv2.putText(frame, "Driver Tracking Lost \u26A0", (img_w//2 - 180, img_h//2), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 255), 2)
                    monitor.process_logic(0.0, 0.0, 0.0, 0.0, (0,0), current_time, is_face_detected=False)

                cv2.putText(frame, "UI Debug OS: [1] Force-Drowsy | [2] Force-Crash | [0] Standard ML Loop | [Q] Exit", (10, img_h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)

                cv2.imshow('Production Driver Monitor OS', frame)
                
                # --- PARALLEL PYGAME ENGINE SYNCHRONIZATION ---
                drowsy_count = len(monitor.drowsy_timestamps)
                should_hazard = sim.update(monitor.final_state, drowsy_count)
                sim.render(monitor.final_state, should_hazard, drowsy_count)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or sim.should_quit(): break
                elif key == ord('1'): monitor.debug_override = "DROWSY"
                elif key == ord('2'): monitor.debug_override = "UNCONSCIOUS"
                elif key == ord('0'): monitor.debug_override = None
                elif key == ord('l'): show_landmarks = not show_landmarks
                elif key == ord('k'): monitor.show_kpi_hud = not monitor.show_kpi_hud
                elif key == ord('d'): simulate_dimming = not simulate_dimming
                
        finally:
            cap.release()
            cv2.destroyAllWindows()
            try:
                import pygame
                pygame.quit()
            except ImportError: pass
            monitor.analytics.print_summary()
            monitor.kpi.output_kpi_summary()

if __name__ == "__main__":
    main()
