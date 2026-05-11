

import cv2
import numpy as np
import math
import torch
import torch.nn as nn
import argparse
import time
import os
from collections import deque
import matplotlib.pyplot as plt


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAVE_DIR = "adas_artifacts"
os.makedirs(SAVE_DIR, exist_ok=True)

FRAME_W = 640
FRAME_H = 360


TTC_BRAKE_THRESHOLD = 1.2


EYE_CLOSED_CONSEC_FRAMES = 6  


def draw_text(img, text, pos=(10,30), color=(0,255,0), scale=0.7, thickness=2):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


class PerceptionLayer:
    def __init__(self, min_area=800):
        self.min_area = min_area

    def detect(self, frame):
        """
        Very simple detector for synthetic rectangle vehicles.
        Returns detections list.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # threshold bright objects (synthetic vehicles drawn bright)
        _, th = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue
            x,y,w,h = cv2.boundingRect(cnt)
            # estimate a crude "distance" from bbox height (larger => closer)
            distance_proxy = 1.0 / (h + 1e-6)  # you can map to meters with calibration
            dets.append({'bbox':(x,y,w,h), 'class':'vehicle', 'score':min(1.0, area/5000.0), 'distance_proxy':distance_proxy})
        return dets

# --------------------------
# 2. Localization & Lane Estimation Layer
#    Returns lane_offset (meters normalized), lane_departure boolean
# --------------------------
class LaneEstimationLayer:
    def __init__(self):
        pass

    def estimate(self, frame):
        """
        Detect lane lines via Canny + Hough and compute lateral offset.
        Returns dict with lane_center_x (pixels), vehicle_center_x (pixels), lane_offset_norm, lane_departure flag.
        """
        h,w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        edges = cv2.Canny(blur, 50, 150)
        # Focus on lower half
        mask = np.zeros_like(edges)
        mask[h//2:, :] = 255
        cropped = cv2.bitwise_and(edges, mask)
        lines = cv2.HoughLinesP(cropped, rho=1, theta=np.pi/180, threshold=30, minLineLength=40, maxLineGap=50)
        # compute average line positions (left & right)
        left_x, right_x = [], []
        if lines is not None:
            for x1,y1,x2,y2 in lines.reshape(-1,4):
                midx = (x1+x2)/2
                # use slope to separate left/right
                slope = (y2-y1)/(x2-x1+1e-6)
                if slope < 0:
                    left_x.append(midx)
                else:
                    right_x.append(midx)
        # lane center:
        if left_x and right_x:
            lane_left = np.mean(left_x)
            lane_right = np.mean(right_x)
            lane_center = (lane_left + lane_right) / 2.0
            veh_center = w/2.0
            # normalized lane offset (-1 .. +1)
            max_offset = w/2.0
            offset_norm = (veh_center - lane_center) / max_offset
            # lane departure if offset magnitude large
            lane_departure = abs(offset_norm) > 0.45
        else:
            lane_center = w/2.0
            offset_norm = 0.0
            lane_departure = False
        return {'lane_center_x':lane_center, 'vehicle_center_x':w/2.0, 'lane_offset_norm':offset_norm, 'lane_departure':lane_departure, 'edges':cropped, 'lines':lines}

# --------------------------
# 3. Distance & TTC Layer
#    Estimate real-ish distance & TTC using consecutive frames / sizes
# --------------------------
class TTC_Estimator:
    def __init__(self, fps=10):
        self.prev_bboxes = {}  # id -> bbox height
        self.fps = fps
        self.next_id = 1

    @staticmethod
    def bbox_to_distance(h, frame_h):
        """
        Map bbox height to distance in meters with a simple inverse relation and calibration constant.
        This is synthetic calibration; replace with stereo/depth for real system.
        """
        # tuned constants for synthetic scenes:
        if h < 5: return 200.0
        # distance ~ k / h
        k = 800.0  # calibration constant (tune it)
        return k / (h + 1e-6)

    def assign_ids_and_estimate(self, detections):
        """
        Assign a simple id per detection based on IoU with previous boxes (very naive).
        Return detections enhanced with 'distance' and 'ttc' keys.
        """
        # For simplicity, skip matching and treat each as new object with no previous speed info.
        results = []
        for det in detections:
            x,y,w,h = det['bbox']
            dist = self.bbox_to_distance(h, FRAME_H)
            # For synthetic test set relative speed unknown; we approximate relative speed based on change in distance_proxy if provided
            # Here we just set relative speed to a small positive value to create TTC values for simulation
            rel_speed = 5.0  # m/s (closing speed) - tune for scenario
            if rel_speed <= 0.01:
                ttc = float('inf')
            else:
                ttc = dist / (rel_speed + 1e-6)
            d = det.copy()
            d['distance_m'] = dist
            d['ttc'] = ttc
            results.append(d)
        return results

# --------------------------
# 4. Collision Avoidance Decision Layer
#    Simple logic: if any object ttc < threshold -> brake/alert
# --------------------------
class CollisionAvoidance:
    def __init__(self, ttc_thresh=TTC_BRAKE_THRESHOLD):
        self.ttc_thresh = ttc_thresh

    def decide(self, detected_with_ttc):
        alerts = []
        for obj in detected_with_ttc:
            if obj['ttc'] < self.ttc_thresh:
                alerts.append({'type':'FCW', 'obj':obj, 'action':'Brake', 'reason':f"TTC {obj['ttc']:.2f}s"})
        return alerts

# --------------------------
# 5. Driver Monitoring Layer (Haar cascades)
#    Detect face and eyes; simple blink/drowsiness heuristic
# --------------------------
class DriverMonitoring:
    def __init__(self):
        # OpenCV ships cascades in cv2.data.haarcascades
        face_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        eye_path = cv2.data.haarcascades + "haarcascade_eye.xml"
        self.face_cascade = cv2.CascadeClassifier(face_path)
        self.eye_cascade = cv2.CascadeClassifier(eye_path)
        self.closed_eye_frames = 0
        self.drowsy = False

    def analyze(self, frame_gray):
        """
        frame_gray: grayscale image of the driver's camera view
        returns driver_state dict: {'face':bbox_or_None, 'eyes_detected':int, 'drowsy':bool}
        """
        faces = self.face_cascade.detectMultiScale(frame_gray, scaleFactor=1.1, minNeighbors=4, minSize=(30,30))
        state = {'face': None, 'eyes_detected':0, 'drowsy': False}
        if len(faces) == 0:
            # no face detected - maybe driver not present / occluded
            self.closed_eye_frames += 1
        else:
            # pick largest face
            faces = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)
            (x,y,w,h) = faces[0]
            state['face'] = (x,y,w,h)
            roi_gray = frame_gray[y:y+h, x:x+w]
            eyes = self.eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=3, minSize=(10,10))
            state['eyes_detected'] = len(eyes)
            # naive drowsiness: if eyes not detected for consecutive frames -> drowsy
            if len(eyes) == 0:
                self.closed_eye_frames += 1
            else:
                self.closed_eye_frames = 0
        self.drowsy = self.closed_eye_frames >= EYE_CLOSED_CONSEC_FRAMES
        state['drowsy'] = self.drowsy
        return state

# --------------------------
# 6. Traffic Sign & Light Recognition (simple color threshold)
# --------------------------
class TrafficSignRecognizer:
    def __init__(self):
        pass

    def detect(self, frame):
        """
        Detect bright red/green circular blobs in the upper region to simulate traffic lights/signs.
        Returns list of {'type':'traffic_light'/'stop_sign', 'color':'red'/'green', 'bbox':...}
        """
        h,w = frame.shape[:2]
        roi = frame[0:h//3, :]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        detections = []
        # red mask (two ranges)
        lower_red1 = np.array([0,120,70]); upper_red1 = np.array([10,255,255])
        lower_red2 = np.array([170,120,70]); upper_red2 = np.array([180,255,255])
        maskr1 = cv2.inRange(hsv, lower_red1, upper_red1)
        maskr2 = cv2.inRange(hsv, lower_red2, upper_red2)
        maskr = cv2.bitwise_or(maskr1, maskr2)
        kernel = np.ones((5,5), np.uint8)
        maskr = cv2.morphologyEx(maskr, cv2.MORPH_CLOSE, kernel)
        cnts, _ = cv2.findContours(maskr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            if area < 200: continue
            x,y,wb,hb = cv2.boundingRect(c)
            detections.append({'type':'traffic_sign', 'color':'red', 'bbox':(x,y,wb,hb)})
        # green
        lower_g = np.array([36, 50, 50]); upper_g = np.array([89, 255, 255])
        maskg = cv2.inRange(hsv, lower_g, upper_g)
        maskg = cv2.morphologyEx(maskg, cv2.MORPH_CLOSE, kernel)
        cnts, _ = cv2.findContours(maskg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            if area < 200: continue
            x,y,wb,hb = cv2.boundingRect(c)
            detections.append({'type':'traffic_sign', 'color':'green', 'bbox':(x,y,wb,hb)})
        return detections

# --------------------------
# 7. Decision Fusion Layer
#    Combine alerts into final action.
# --------------------------
class DecisionFusion:
    def __init__(self):
        pass

    def fuse(self, perception_out, lane_out, ttc_alerts, driver_state, traffic_signs):
        """
        Simple priority-based fusion:
          - Highest priority: collision avoidance (Brake)
          - Next: red traffic_sign -> Stop/Brake
          - Next: driver drowsy -> alert (but don't override brake)
          - Next: lane departure -> steer to center
        Returns dict: {'action':str, 'reasons':list}
        """
        reasons = []
        action = "Keep"
        # collision
        if len(ttc_alerts) > 0:
            action = "Brake"
            reasons.append("FCW/AEB")
            # you could prefer center steer + brake if lane departure also true
            return {'action':action, 'reasons':reasons}
        # traffic sign
        for s in traffic_signs:
            if s['color'] == 'red':
                action = "Brake"
                reasons.append("Red signal")
                return {'action':action, 'reasons':reasons}
        # driver drowsy
        if driver_state.get('drowsy', False):
            reasons.append("Driver Drowsy")
            action = "Alert"  # maybe haptic/visual
        # lane departure
        if lane_out.get('lane_departure', False):
            # steer direction: offset positive -> vehicle right of center -> steer left
            off = lane_out['lane_offset_norm']
            if off > 0:
                reasons.append("Lane departure (steer left)")
                action = "SteerLeft" if action == "Keep" else action  # don't override Brake
            elif off < 0:
                reasons.append("Lane departure (steer right)")
                action = "SteerRight" if action == "Keep" else action
        if action == "Keep" and len(reasons)==0:
            reasons.append("Nominal")
        return {'action':action, 'reasons':reasons}

# --------------------------
# 8. Actuation Layer (simple kinematic)
# --------------------------
class SimpleKinematic:
    def __init__(self, x=0.0, y=0.0, heading=0.0, speed=15.0):
        self.x, self.y, self.h, self.v = x,y,heading,speed

    def apply(self, action, dt=0.1):
        if action == "Brake":
            self.v = max(0.0, self.v - 8.0*dt)  # strong decel
        elif action == "SteerLeft":
            self.h += 0.06
        elif action == "SteerRight":
            self.h -= 0.06
        # integrate
        self.x += self.v * math.cos(self.h) * dt
        self.y += self.v * math.sin(self.h) * dt
        # small friction
        self.v = max(0.0, self.v - 0.2*dt)
        return (self.x, self.y, self.h, self.v)

# --------------------------
# Simple decision head as small torch module (for export)
# --------------------------
class DecisionHead(nn.Module):
    """
    Example neural decision head that accepts fused inputs (vector):
      [min_ttc, lane_offset_norm, driver_drowsy_flag, traffic_red_flag, ego_speed_norm]
    and outputs logits for actions [Keep,Brake,SteerLeft,SteerRight,Alert]
    """
    def __init__(self, in_features=5, num_classes=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes)
        )

    def forward(self, x):
        return self.net(x)

# --------------------------
# Synthetic scene generator (frames with lanes, vehicles, lights)
# --------------------------
def synth_frame(frame_w=FRAME_W, frame_h=FRAME_H, vehicle_specs=None, light_color=None):
    """
    Returns colored BGR numpy frame. vehicle_specs: list of dicts {'x','y','w','h','color'}
    light_color: None/'red'/'green'
    """
    img = np.zeros((frame_h, frame_w, 3), dtype=np.uint8) + 40  # dark gray road background
    # draw lanes (two lane lines)
    cv2.line(img, (int(frame_w*0.25), frame_h), (int(frame_w*0.25), int(frame_h*0.4)), (255,255,255), 4)
    cv2.line(img, (int(frame_w*0.75), frame_h), (int(frame_w*0.75), int(frame_h*0.4)), (255,255,255), 4)
    # center dashed
    for y in range(frame_h, 0, -60):
        cv2.line(img, (frame_w//2, y), (frame_w//2, y-30), (255,255,255), 2)

    # vehicles (rectangles)
    if vehicle_specs is not None:
        for v in vehicle_specs:
            x,y,w,h = v['x'], v['y'], v['w'], v['h']
            color = v.get('color', (200,200,200))
            cv2.rectangle(img, (x,y), (x+w, y+h), color, -1)
            # add some highlight to make thresholding easier
            cv2.rectangle(img, (x+3,y+3), (x+w-3, y+h-3), (220,220,220), 1)

    # traffic light in top-left
    if light_color is not None:
        if light_color == 'red':
            cv2.circle(img, (50,50), 12, (0,0,255), -1)
        elif light_color == 'green':
            cv2.circle(img, (50,50), 12, (0,255,0), -1)

    return img

# --------------------------
# Main demo & closed-loop run
# --------------------------
def run_demo(show_gui=True, use_webcam=False):
    # instantiate modules
    percep = PerceptionLayer(min_area=1000)
    lane = LaneEstimationLayer()
    ttc_est = TTC_Estimator(fps=10)
    coll_avoid = CollisionAvoidance(TTC_BRAKE_THRESHOLD)
    driver_mon = DriverMonitoring()
    sign_rec = TrafficSignRecognizer()
    fusion = DecisionFusion()
    actuator = SimpleKinematic()

    # Torch decision head (example) saved for export
    decision_head = DecisionHead(in_features=5, num_classes=5).to(DEVICE)
    # random init or you can train it on synthetic data later

    # Simulation parameters
    steps = 120
    fps = 10
    delay = int(1000 / fps)

    # prepare synthetic vehicles list (simulate lead vehicle)
    vehicles = [{'x':FRAME_W//2 - 30, 'y':FRAME_H//2 - 40, 'w':60, 'h':40, 'color':(180,180,180)}]

    # simple dynamic: vehicle moves closer by increasing height each step (simulate closing distance)
    for t in range(steps):
        # update synthetic vehicle (increase size to simulate approach)
        for v in vehicles:
            v['h'] = min(120, v['h'] + 1 + (t//30))  # grows over time (closer)
            v['y'] = FRAME_H//2 - v['h']  # keep bottom anchored approx

        # alternate traffic light at certain intervals
        if t < 40:
            light = None
        elif t < 80:
            light = 'red'
        else:
            light = 'green'

        frame = synth_frame(vehicle_specs=vehicles, light_color=light)

        # Perception
        dets = percep.detect(frame)
        dets_with_ttc = ttc_est.assign_ids_and_estimate(dets)

        # visualize detections
        vis = frame.copy()
        for d in dets_with_ttc:
            x,y,w,h = d['bbox']
            cv2.rectangle(vis, (x,y), (x+w,y+h), (0,255,255), 2)
            draw_text(vis, f"{d['class']} ttc:{d['ttc']:.2f}s", (x, y-8), color=(0,255,255), scale=0.5)

        # Lane estimation
        lane_out = lane.estimate(frame)
        # draw lane lines (if any)
        if lane_out.get('lines') is not None:
            for ln in lane_out['lines'].reshape(-1,4):
                x1,y1,x2,y2 = ln
                cv2.line(vis, (x1,y1), (x2,y2+FRAME_H//2), (0,255,0), 2)

        # Traffic signs
        signs = sign_rec.detect(frame)
        for s in signs:
            sx,sy,sw,sh = s['bbox']
            cv2.rectangle(vis, (sx,sy), (sx+sw, sy+sh), (0,0,255) if s['color']=='red' else (0,255,0), 2)
            draw_text(vis, f"{s['color']}", (sx, sy-10))

        # Driver monitoring: for demo we create a synthetic small face patch (or use webcam)
        # create synthetic driver face region: simple circle image
        driver_frame = np.zeros((200,200,3), dtype=np.uint8) + 120
        # create eyes (open/closed by frame index)
        eye_closed = (t%60) > 45  # simulate blink/drowsy near the end of cycle
        # draw face
        cv2.circle(driver_frame, (100,100), 60, (200,180,150), -1)
        # eyes
        eye_color = (0,0,0)
        if eye_closed:
            # draw thin lines for closed eyes
            cv2.line(driver_frame, (70,90), (90,90), eye_color, 3)
            cv2.line(driver_frame, (110,90), (130,90), eye_color, 3)
        else:
            cv2.circle(driver_frame, (80,90), 8, eye_color, -1)
            cv2.circle(driver_frame, (120,90), 8, eye_color, -1)
        # convert to grayscale and analyze
        d_gray = cv2.cvtColor(driver_frame, cv2.COLOR_BGR2GRAY)
        driver_state = driver_mon.analyze(d_gray)

        # Collision avoidance
        ttc_alerts = coll_avoid.decide(dets_with_ttc)

        # Decision fusion
        fused = fusion.fuse(perception_out=dets_with_ttc, lane_out=lane_out, ttc_alerts=ttc_alerts, driver_state=driver_state, traffic_signs=signs)

        # Actuation
        state = actuator.apply(fused['action'], dt=0.1)

        # Overlay info
        draw_text(vis, f"Action: {fused['action']}", (10,20), color=(0,255,0))
        draw_text(vis, f"Reasons: {','.join(fused['reasons'])}", (10,40), color=(0,255,0), scale=0.5)
        draw_text(vis, f"Driver drowsy: {driver_state['drowsy']}", (10,60), color=(0,200,255), scale=0.5)
        draw_text(vis, f"Vehicle state x:{state[0]:.1f} y:{state[1]:.1f} v:{state[3]:.1f}", (10,80), color=(255,200,0), scale=0.5)

        # Show driver patch
        if show_gui:
            small = cv2.resize(driver_frame, (160,160))
            vis[10:170, FRAME_W-170:FRAME_W-10] = small

        # show frame
        if show_gui:
            cv2.imshow("ADAS Perception", vis)
            if cv2.waitKey(delay) & 0xFF == ord('q'):
                break

    if show_gui:
        cv2.destroyAllWindows()

    # Save final actuator state and simple log
    print("Final vehicle state:", state)
    # Export decision head TorchScript example
    sample_input = torch.zeros((1,5), dtype=torch.float32).to(DEVICE)
    try:
        traced = torch.jit.trace(decision_head.cpu(), sample_input.cpu())
        traced.save(os.path.join(SAVE_DIR, "decision_head_ts.pt"))
        print("Saved TorchScript decision head to", os.path.join(SAVE_DIR, "decision_head_ts.pt"))
    except Exception as e:
        print("TorchScript export failed:", e)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--webcam", action="store_true", help="Use webcam for driver monitoring demo")
    parser.add_argument("--no-gui", action="store_true", help="Don't show OpenCV windows")
    args = parser.parse_args()
    # For now the pipeline uses synthetic driver frames unless --webcam provided.
    run_demo(show_gui=not args.no_gui, use_webcam=args.webcam)
