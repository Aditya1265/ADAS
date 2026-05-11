import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO
import time
import threading # <-- Added for non-blocking Arduino reads
import serial    # <-- Added for Arduino communication
from collections import deque
import platform

class BikeADASEngine:
    def __init__(self, port="COM3"): # Change COM3 to your Arduino's port
        print("[SYSTEM] Booting Bike ADAS Engine...")
        
        # --- ARDUINO SERIAL BRIDGE ---
        self.arduino = None
        self.distance_cm = -1
        self.cabin_temp_alarm = False
        self.last_cmd_time = 0 
        
        try:
            self.arduino = serial.Serial(port, 9600, timeout=0.1)
            print(f"[SYSTEM] Arduino Connected on {port}!")
            # Start a background thread to listen to the Arduino without lagging the video
            threading.Thread(target=self._read_arduino_telemetry, daemon=True).start()
        except Exception as e:
            print(f"[WARNING] Arduino not connected ({e}). Running in Vision-Only Mode.")

        # --- PERCEPTION ---
        self.model = YOLO('yolov8n.pt') 
        
        # --- DMS (Driver Monitoring) ---
        self.mp_face = mp.solutions.face_mesh
        self.face_mesh = self.mp_face.FaceMesh(refine_landmarks=True)
        
        self.ear_history = deque(maxlen=10) 
        self.EAR_THRESH = 0.22
        self.closed_start_time = None
        
        # --- VEHICLE DYNAMICS (Physics Engine) ---
        self.MAX_SPEED = 80.0
        self.current_speed = 0.0
        self.lean_angle = 0.0
        self.throttle = 1.0
        
        # --- LOCALIZATION ---
        self.lane_offset = 0.0

    def _read_arduino_telemetry(self):
        """Background thread that constantly reads data from the Arduino"""
        while self.arduino and self.arduino.is_open:
            try:
                if self.arduino.in_waiting > 0:
                    line = self.arduino.readline().decode('utf-8').strip()
                    if line.startswith("DIST:"):
                        self.distance_cm = int(line.split(':')[1])
                    elif line == "ALARM_CABIN_TEMP":
                        self.cabin_temp_alarm = True
            except Exception:
                pass

    def send_arduino_command(self, cmd):
        """Sends commands to the Arduino with a slight cooldown to prevent crashing the serial port"""
        if self.arduino and (time.time() - self.last_cmd_time > 0.5):
            try:
                self.arduino.write((cmd + '\n').encode('utf-8'))
                self.last_cmd_time = time.time()
            except Exception:
                pass
        
    def trigger_alarm(self, freq=1000, duration=100):
        if platform.system() == "Windows":
            import winsound
            winsound.Beep(freq, duration)
        else:
            print('\a', end='', flush=True)

    def calculate_smoothed_ear(self, landmarks):
        def dist(p1_idx, p2_idx):
            p1, p2 = landmarks[p1_idx], landmarks[p2_idx]
            return np.linalg.norm(np.array([p1.x, p1.y]) - np.array([p2.x, p2.y]))

        v1 = dist(386, 374); v2 = dist(387, 373); h = dist(362, 263)
        raw_ear = (v1 + v2) / (2.0 * h)
        
        self.ear_history.append(raw_ear)
        return sum(self.ear_history) / len(self.ear_history)

    def process_lane_dynamics(self, frame, h, w):
        roi = frame[int(h*0.6):, :]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
        
        M = cv2.moments(thresh)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            self.lane_offset = (cx - w/2) / (w/2)
        else:
            cx = w // 2

        overlay = frame.copy()
        pts = np.array([
            [w//2 - 40, int(h*0.6)],
            [w//2 + 40, int(h*0.6)],
            [cx + 150, h],
            [cx - 150, h]
        ], np.int32)
        
        cv2.fillPoly(overlay, [pts], (255, 150, 0))
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        return frame

    def update_physics(self):
        if self.lean_angle > 0: self.lean_angle = max(0, self.lean_angle - 0.5)
        if self.lean_angle < 0: self.lean_angle = min(0, self.lean_angle + 0.5)

        cornering_factor = 1.0 - (abs(self.lean_angle) / 50.0)**2
        target_speed = self.MAX_SPEED * self.throttle * max(0.2, cornering_factor)

        if self.current_speed < target_speed:
            self.current_speed += 0.8 
        elif self.current_speed > target_speed:
            self.current_speed -= 1.5 

    def draw_hud(self, frame, w, h, status, color, ear, closed_time):
        cv2.rectangle(frame, (0, 0), (w, 120), (0, 0, 0), -1)
        
        # Engine Telemetry
        cv2.putText(frame, f"SYSTEM: {status}", (20, 35), 1, 1.2, color, 2)
        cv2.putText(frame, f"SPEED: {self.current_speed:.1f} KM/H", (20, 70), 1, 1.2, (255, 255, 255), 2)
        cv2.putText(frame, f"LEAN: {abs(self.lean_angle):.1f} DEG", (20, 105), 1, 1.0, (255, 200, 0), 2)
        
        # DMS Telemetry
        cv2.putText(frame, f"DMS EAR: {ear:.2f}", (w - 250, 35), 1, 1.2, (0, 255, 255), 2)
        if closed_time > 0:
            cv2.putText(frame, f"WARN: {closed_time:.1f}s", (w - 250, 70), 1, 1.2, (0, 0, 255), 2)

        # --- HARDWARE SENSOR TELEMETRY (NEW) ---
        dist_str = f"{self.distance_cm} cm" if self.distance_cm >= 0 else "N/A"
        dist_color = (0, 0, 255) if (0 <= self.distance_cm < 40) else (0, 255, 0)
        cv2.putText(frame, f"RADAR: {dist_str}", (w - 250, 105), 1, 1.0, dist_color, 2)

        # Draw a massive warning if the Arduino detects high cabin temps
        if self.cabin_temp_alarm:
            cv2.putText(frame, "CABIN OVERHEATING!", (w//2 - 250, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)

    def start(self):
        cap = cv2.VideoCapture(0)
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success: break
            h, w = frame.shape[:2]
            
            self.update_physics()
            frame = self.process_lane_dynamics(frame, h, w)
            results = self.model(frame, verbose=False)[0]
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            dms_results = self.face_mesh.process(rgb_frame)
            
            closed_duration = 0
            current_ear = 0.35
            
            if dms_results.multi_face_landmarks:
                landmarks = dms_results.multi_face_landmarks[0].landmark
                current_ear = self.calculate_smoothed_ear(landmarks)
                
                left_iris = 468; right_iris = 473
                for idx in [left_iris, right_iris]:
                    pt = landmarks[idx]
                    cv2.circle(frame, (int(pt.x * w), int(pt.y * h)), 4, (0, 255, 0), -1)

                if current_ear < self.EAR_THRESH:
                    if self.closed_start_time is None: self.closed_start_time = time.time()
                    closed_duration = time.time() - self.closed_start_time
                else:
                    self.closed_start_time = None

            status = "AUTOPILOT ENGAGED"
            hud_color = (0, 255, 0)
            self.throttle = 1.0 

            # --- ARDUINO OVERRIDE LOGIC ---
            # If the physical hardware radar detects an object extremely close
            if 0 < self.distance_cm < 40:
                status = "HW RADAR: BRAKING!"
                hud_color = (0, 0, 255)
                self.throttle = 0.0

            # YOLO Collision Logic
            for box in results.boxes:
                if int(box.cls[0]) in [2, 3, 5, 7]: 
                    x1, _, x2, _ = map(int, box.xyxy[0])
                    dist = (800 * 1.8) / (x2 - x1 + 1e-6)
                    cv2.rectangle(frame, (x1, int(box.xyxy[0][1])), (x2, int(box.xyxy[0][3])), (0, 255, 0), 2)
                    if dist < 4.0:
                        status = "FCW: BRAKING!"
                        hud_color = (0, 0, 255)
                        self.throttle = 0.0 
                        self.send_arduino_command("BRAKE_ALERT") # Tell hardware to stop motor

            # Lean Logic
            if abs(self.lean_angle) > 35.0:
                status = "TCS: CORNERING SPEED REDUCED"
                hud_color = (0, 165, 255) 
                self.send_arduino_command("LANE_WARN") # Tell hardware to twitch servo

            # Drowsiness Logic
            # Drowsiness Logic
            if closed_duration >= 4.0:
                status = "CRITICAL: DRIVER ASLEEP"
                hud_color = (0, 0, 255)
                self.throttle = 0.0 # Cut the engine
                # THIS IS THE TRIGGER: Tell Arduino to take over
                self.send_arduino_command("TAKEOVER_DROWSY") 
                self.trigger_alarm(2000, 300)
                
            elif 1.0 <= closed_duration < 4.0:
                status = "WARNING: DROWSY"
                hud_color = (0, 255, 255)
                self.send_arduino_command("WARN_DROWSY") 
                self.trigger_alarm(1000, 100)

            self.draw_hud(frame, w, h, status, hud_color, current_ear, closed_duration)
            cv2.imshow("BAS Engine v2.0 (Hardware Linked)", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            elif key == ord('a'): self.lean_angle = max(-45.0, self.lean_angle - 8.0)
            elif key == ord('d'): self.lean_angle = min(45.0, self.lean_angle + 8.0)
            elif key == ord('w'): self.throttle = 1.0 
            elif key == ord('s'): self.throttle = 0.0 

        cap.release()
        cv2.destroyAllWindows()
        if self.arduino:
            self.arduino.close()

if __name__ == "__main__":
    # If your Arduino is on a different port, change it here (e.g., 'COM5' or '/dev/ttyUSB0')
    engine = BikeADASEngine(port="COM3") 
    engine.start()