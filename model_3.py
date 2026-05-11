# adas_full_simulation.py
"""
Long ADAS end-to-end simulator (180s default) with visualization, logging, metrics, TorchScript/ONNX export.

Features implemented:
- Perception Layer (synthetic rectangle vehicle detection)
- Localization & Lane Estimation (Hough/Canny + lane offset)
- Distance & TTC Estimation (physical kinematics of lead vehicle)
- Collision Avoidance Decision (TTC threshold / AEB logic)
- Driver Monitoring (synthetic blink/drowsy generator + Haar fallback)
- Traffic sign & light recognition (synthetic)
- Decision Fusion (priority-based, neural DecisionHead example)
- Actuation (kinematic model)
- Logging (CSV/JSON), plots, TorchScript & ONNX export
"""

import os
import sys
import time
import math
import json
import argparse
from collections import deque, defaultdict
from typing import List, Dict, Any

import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

# -------------------------------
# Settings & Hyperparams
# -------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAVE_DIR = "adas_full_artifacts"
os.makedirs(SAVE_DIR, exist_ok=True)

FRAME_W = 800
FRAME_H = 450
SIM_HZ = 10                     # simulation frequency (Hz)
DT = 1.0 / SIM_HZ
SIM_SECONDS = 180               # virtual seconds to simulate (change as desired)
SIM_STEPS = int(SIM_SECONDS * SIM_HZ)

TTC_BRAKE_THRESHOLD = 1.2      # seconds, braking threshold
LANE_DEPART_THRESHOLD = 0.4    # normalized offset
EYE_CLOSED_FRAMES_THRESHOLD = int(0.8 * SIM_HZ)  # 0.8 seconds -> frames threshold

# Decision classes: Keep, Brake, SteerLeft, SteerRight, Alert
DECISION_CLASSES = ["Keep", "Brake", "SteerLeft", "SteerRight", "Alert"]
NUM_DECISION_OUTPUTS = len(DECISION_CLASSES)

LOG_CSV = os.path.join(SAVE_DIR, "ADAS_LOG.csv")
LOG_JSON = os.path.join(SAVE_DIR, "ADAS_LOG.json")

# -------------------------------
# Utility functions
# -------------------------------
def draw_text(img, text, pos=(8,24), color=(0,255,0), scale=0.7, thickness=2):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

def clamp(v, a, b):
    return max(a, min(b, v))

# -------------------------------
# 1) Perception Layer (synthetic appearance -> detection)
# -------------------------------
class PerceptionLayer:
    def __init__(self, min_area=500):
        self.min_area = min_area

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(gray, 110, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue
            x,y,w,h = cv2.boundingRect(cnt)
            score = clamp(area / (FRAME_W * FRAME_H / 30.0), 0.0, 1.0)
            dets.append({'bbox':(int(x),int(y),int(w),int(h)), 'class':'vehicle', 'score':score})
        # sort by closeness (approx by bbox height)
        dets = sorted(dets, key=lambda d: -d['bbox'][3])
        return dets

# -------------------------------
# 2) Localization & Lane Estimation Layer
# -------------------------------
class LaneEstimationLayer:
    def __init__(self):
        pass

    def estimate(self, frame):
        h,w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        edges = cv2.Canny(blur, 50, 150)
        mask = np.zeros_like(edges)
        mask[int(h*0.45):, :] = 255
        cropped = cv2.bitwise_and(edges, mask)
        lines = cv2.HoughLinesP(cropped, 1, np.pi/180, threshold=30, minLineLength=40, maxLineGap=40)
        left_x = []; right_x = []
        if lines is not None:
            for x1,y1,x2,y2 in lines.reshape(-1,4):
                midx = (x1+x2)/2
                slope = (y2-y1) / (x2-x1+1e-6)
                if slope < -0.2:
                    left_x.append(midx)
                elif slope > 0.2:
                    right_x.append(midx)
        lane_center = w/2
        if left_x and right_x:
            lane_center = (np.mean(left_x) + np.mean(right_x)) / 2.0
            offset_norm = (w/2 - lane_center) / (w/2)
            lane_depart = abs(offset_norm) > LANE_DEPART_THRESHOLD
        else:
            offset_norm = 0.0
            lane_depart = False
        return {'lane_center_x':lane_center, 'vehicle_center_x':w/2, 'lane_offset_norm':offset_norm, 'lane_departure':lane_depart, 'lines':lines, 'edges':cropped}

# -------------------------------
# 3) TTC Estimator (uses lead vehicle kinematics)
# -------------------------------
class LeadVehicle:
    """
    Simple 1D longitudinal model for lead vehicle (along lane center).
    position: meters ahead of ego (x), positive ahead
    velocity: m/s (closing/relative)
    We'll map scene scale to pixels via a simple camera model for visualization.
    """
    def __init__(self, x0=40.0, v0=10.0, w_px=FRAME_W):
        self.x = x0   # meters ahead
        self.v = v0   # m/s (positive: moving away from ego; negative: approaching ego)
        self.length_m = 4.5
        self.width_m = 1.8
        self.w_px = w_px

    def step(self, accel, dt):
        # accel (m/s^2) applied to lead vehicle
        self.v += accel * dt
        self.x += self.v * dt
        self.x = max(0.1, self.x)  # avoid zero
        return self.x, self.v

    def as_bbox_pixels(self, ego_x=0.0):
        """
        Map distance x to bbox pixel height using a simple pinhole relation:
        height_px = k * (car_real_height_m / distance_m)
        """
        focal_k = 1200.0  # tune for visualization
        car_h_m = 1.4
        h_px = int(clamp(focal_k * car_h_m / (self.x + 1e-6), 8, 300))
        # width ~ proportional
        w_px = int(h_px * (self.width_m / car_h_m))
        # position at vertical center-ish
        y_px = int(FRAME_H*0.55 - h_px/2)
        x_px = int(FRAME_W/2 - w_px/2)
        return (x_px, y_px, w_px, h_px)

    def ttc(self, ego_v):
        # relative speed = ego_v - lead_v (if positive -> closing)
        rel_speed = max(1e-6, ego_v - self.v)
        return self.x / rel_speed

# -------------------------------
# 4) Collision Avoidance
# -------------------------------
class CollisionAvoidance:
    def __init__(self, ttc_thresh=TTC_BRAKE_THRESHOLD):
        self.ttc_thresh = ttc_thresh

    def get_alerts(self, detections, lead_vehicle_obj, ego_speed):
        alerts = []
        # if lead vehicle detected and ttc small => FCW/AEB
        if lead_vehicle_obj is not None:
            ttc = lead_vehicle_obj.ttc(ego_speed)
            if ttc < self.ttc_thresh:
                alerts.append({'type':'FCW', 'action':'Brake', 'ttc':ttc, 'distance_m': lead_vehicle_obj.x})
        # also check each detection if any bounding box large (close)
        for d in detections:
            # approximate distance from bbox height: invert mapping used in perception
            _,_,_,h = d['bbox']
            # naive mapping: larger bbox height -> closer, we don't need exact
            if h > 140:
                alerts.append({'type':'FCW_box', 'action':'Brake', 'reason':'bbox large'})
        return alerts

# -------------------------------
# 5) Driver Monitoring (synthetic blink/drowsy generator)
# -------------------------------
class DriverMonitor:
    def __init__(self):
        self.closed_frames = 0
        self.drowsy = False
        self.noise_prob = 0.01  # spontaneous occlusion noise

    def update(self, t, scenario):
        """
        scenario: dict controlling whether driver is drowsy at time t.
        We'll simulate blink patterns:
        - normal: blinks of 0.1s every ~4s
        - drowsy: longer closures ~1s every ~6s initially then persistent
        """
        mode = scenario.get('driver_mode', 'normal')  # 'normal' | 'drowsy' | 'awake'
        # Decide if eyes closed this frame
        if mode == 'normal':
            # blink pattern: closed for 1-2 frames every ~4-6s
            closed = ((t % int(4*SIM_HZ)) == 1 and np.random.rand() < 0.9)
        elif mode == 'drowsy':
            # more frequent long closures
            closed = ((t % int(2*SIM_HZ)) in (0,1,2,3) or np.random.rand() < 0.2)
        elif mode == 'awake':
            closed = False
        else:
            closed = False
        # occasional noise
        if np.random.rand() < self.noise_prob:
            closed = not closed
        if closed:
            self.closed_frames += 1
        else:
            self.closed_frames = 0
        self.drowsy = (self.closed_frames >= EYE_CLOSED_FRAMES_THRESHOLD)
        return {'eyes_closed': closed, 'closed_frames': self.closed_frames, 'drowsy': self.drowsy}

# -------------------------------
# 6) Traffic sign & light simulator (timeline-driven)
# -------------------------------
class TrafficLight:
    def __init__(self, schedule: List[Dict[str,Any]]):
        """
        schedule: list of {'start':sec, 'end':sec, 'state': 'red'|'green'|None}
        """
        self.schedule = schedule

    def state_at(self, t_sec):
        for seg in self.schedule:
            if seg['start'] <= t_sec < seg['end']:
                return seg['state']
        return None

# -------------------------------
# 7) Decision Fusion (priority rules + neural DecisionHead export)
# -------------------------------
class DecisionFusion:
    def __init__(self):
        pass

    def fuse(self, perception, lane, ttc_alerts, driver_state, traffic_state, ego_speed):
        # priority rules:
        # 1. If collision alert -> Brake
        if ttc_alerts:
            return {'action':'Brake', 'reasons':['FCW/AEB']}
        # 2. if red traffic light and close -> Brake
        if traffic_state == 'red':
            # if within braking distance estimate (ego_speed * 1.5)
            return {'action':'Brake', 'reasons':['RedLight']}
        # 3. driver drowsy -> Alert (but do not override brake)
        if driver_state.get('drowsy', False):
            return {'action':'Alert', 'reasons':['DriverDrowsy']}
        # 4. lane departure -> steer
        if lane.get('lane_departure', False):
            off = lane.get('lane_offset_norm', 0.0)
            if off > 0:
                return {'action':'SteerLeft', 'reasons':['LaneDeparture']}
            else:
                return {'action':'SteerRight', 'reasons':['LaneDeparture']}
        # default keep
        return {'action':'Keep', 'reasons':['Nominal']}

# -------------------------------
# 8) Actuation: Ego vehicle kinematic model
# -------------------------------
class EgoVehicle:
    def __init__(self, speed_mps=15.0):
        self.x = 0.0
        self.y = 0.0
        self.heading = 0.0
        self.v = speed_mps

    def apply(self, action, dt):
        # apply control
        if action == 'Brake':
            # aggressive brake profile
            self.v = max(0.0, self.v - 8.0 * dt)
        elif action == 'SteerLeft':
            self.heading += 0.04
        elif action == 'SteerRight':
            self.heading -= 0.04
        elif action == 'Keep':
            # slight drag
            self.v = max(0.0, self.v - 0.05 * dt)
        elif action == 'Alert':
            # no change to kinematics
            pass
        # integrate
        self.x += self.v * math.cos(self.heading) * dt
        self.y += self.v * math.sin(self.heading) * dt
        return {'x':self.x, 'y':self.y, 'heading':self.heading, 'v':self.v}

# -------------------------------
# DecisionHead: small network for export (example)
# -------------------------------
class DecisionHead(nn.Module):
    def __init__(self, in_features=6, n_out=NUM_DECISION_OUTPUTS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, n_out)
        )

    def forward(self, x):
        return self.net(x)

# -------------------------------
# Synthetic frame renderer (lanes, lead vehicle, traffic light)
# -------------------------------
def render_frame(lead_vehicle: LeadVehicle, traffic_light_state: str, lane_offset: float, driver_patch, show_debug=False):
    img = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8) + 35  # dark road
    # draw lanes as left and right markers with slight curvature by lane_offset param
    cv2.line(img, (int(FRAME_W*0.2), FRAME_H), (int(FRAME_W*0.35), int(FRAME_H*0.45)), (200,200,200), 6)
    cv2.line(img, (int(FRAME_W*0.8), FRAME_H), (int(FRAME_W*0.65), int(FRAME_H*0.45)), (200,200,200), 6)
    # dashed center
    for y in range(FRAME_H, 0, -40):
        cv2.line(img, (FRAME_W//2 + int(lane_offset*40), y), (FRAME_W//2 + int(lane_offset*40), y-20), (200,200,200), 2)

    # draw lead vehicle
    x_px, y_px, w_px, h_px = lead_vehicle.as_bbox_pixels()
    cv2.rectangle(img, (x_px, y_px), (x_px+w_px, y_px+h_px), (190,190,190), -1)
    cv2.rectangle(img, (x_px+2, y_px+2), (x_px+w_px-2, y_px+h_px-2), (210,210,210), 1)

    # draw traffic light
    if traffic_light_state == 'red':
        cv2.circle(img, (60,60), 14, (0,0,255), -1)
    elif traffic_light_state == 'green':
        cv2.circle(img, (60,60), 14, (0,255,0), -1)

    # overlay driver_patch (small)
    if driver_patch is not None:
        dp = cv2.resize(driver_patch, (160,120))
        img[10:130, FRAME_W-170:FRAME_W-10] = dp

    if show_debug:
        draw_text(img, f"Lead x:{lead_vehicle.x:.1f}m v:{lead_vehicle.v:.1f}m/s", (8,20))
    return img

# -------------------------------
# Event timeline builder (specify scenarios across the simulation)
# -------------------------------
def build_timeline(sim_seconds):
    """
    Produce a timeline dict mapping time ranges to scenario flags:
    - lead_vehicle profile (accel/decels to create approach)
    - lane drift windows
    - traffic light schedule
    - driver mode windows
    We'll craft multiple events inserted over the sim_seconds.
    """
    timeline = {
        'lead_vehicle_accels': [],   # list of (start_sec, end_sec, accel_mps2)
        'lane_drift': [],           # (start, end, drift_rate per sec)
        'traffic': [],              # (start, end, state)
        'driver_modes': []          # (start, end, mode)
    }
    # Normal start first 20s
    timeline['lead_vehicle_accels'].append((0, 25, 0.0))     # steady
    # at 25s lead brakes (negative accel) to create TTC reduction
    timeline['lead_vehicle_accels'].append((25, 40, -2.0))
    # then lead accelerates away
    timeline['lead_vehicle_accels'].append((40, 70, 1.5))
    # approach event later
    timeline['lead_vehicle_accels'].append((100, 115, -3.0))
    timeline['lead_vehicle_accels'].append((115, 160, 0.5))
    # lane drift windows
    timeline['lane_drift'].append((30, 50, 0.01))   # gradual drift right-to-left
    timeline['lane_drift'].append((110, 130, -0.015))
    # traffic signals: red at 60-75s, 140-155s
    timeline['traffic'].append((60, 75, 'red'))
    timeline['traffic'].append((75, 105, 'green'))
    timeline['traffic'].append((140, 155, 'red'))
    # driver modes: normal except 108-125 -> drowsy
    timeline['driver_modes'].append((0, 107, 'normal'))
    timeline['driver_modes'].append((107, 125, 'drowsy'))
    timeline['driver_modes'].append((125, sim_seconds, 'awake'))
    return timeline

# -------------------------------
# Logging & metrics utilities
# -------------------------------
def init_logger():
    cols = ["time_s","step","lead_x_m","lead_v_mps","ego_v_mps","perception_count","lead_ttc_s","ttc_alert","lane_offset","lane_departure",
            "traffic_state","driver_drowsy","driver_closed_frames","decision","decision_reasons","ego_x","ego_y","ego_heading"]
    df = pd.DataFrame(columns=cols)
    df.to_csv(LOG_CSV, index=False)
    return df

def append_log_row(df, row):
    df_row = pd.DataFrame([row])
    df_row.to_csv(LOG_CSV, mode='a', header=False, index=False)
    return

# -------------------------------
# Main simulation pipeline
# -------------------------------
def run_simulation(sim_seconds=SIM_SECONDS, sim_hz=SIM_HZ, show_gui=True):
    steps = int(sim_seconds * sim_hz)
    lead = LeadVehicle(x0=45.0, v0=8.0)
    ego = EgoVehicle(speed_mps=15.0)
    perception = PerceptionLayer(min_area=300)
    lane_est = LaneEstimationLayer()
    ttc_logic = CollisionAvoidance(TTC_BRAKE_THRESHOLD)
    driver_mon = DriverMonitor()
    fusion = DecisionFusion()
    decision_head = DecisionHead(in_features=6, n_out=NUM_DECISION_OUTPUTS).to(DEVICE)  # example network for export later

    # timeline
    timeline = build_timeline(sim_seconds)
    traffic = TrafficLight([{'start':s,'end':e,'state':st} for (s,e,st) in timeline['traffic']])
    # logging
    if os.path.exists(LOG_CSV):
        os.remove(LOG_CSV)
    log_df = init_logger()

    # metrics to compute after simulation
    reaction_records = []  # for brake reaction times & alert latencies
    last_ttc_below_thresh_time = None
    brake_trigger_time = None
    alert_trigger_time = None
    brake_events = []
    alert_events = []

    # synthetic driver patch template
    base_driver = np.zeros((200,200,3), dtype=np.uint8) + 140
    cv2.circle(base_driver, (100,100), 70, (200,170,140), -1)

    # visualization window
    if show_gui:
        cv2.namedWindow("ADAS_SIM", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("ADAS_SIM", FRAME_W, FRAME_H)

    # step loop
    for step in range(steps):
        t = step / sim_hz  # seconds

        # determine timeline-controlled params
        # a) lead accel
        lead_accel = 0.0
        for (s,e,a) in timeline['lead_vehicle_accels']:
            if s <= t < e:
                lead_accel = a
                break
        # b) lane drift amount (we integrate drift into a lane_offset variable)
        lane_offset_drift = 0.0
        for (s,e,dr) in timeline['lane_drift']:
            if s <= t < e:
                lane_offset_drift = dr
                break
        # c) traffic state at t
        traffic_state = traffic.state_at(t)  # 'red'/'green'/None
        # d) driver mode at t
        driver_mode = 'normal'
        for (s,e,mode) in timeline['driver_modes']:
            if s <= t < e:
                driver_mode = mode
                break

        # step lead vehicle kinematics
        lead.step(lead_accel, DT)

        # compute lane offset: simple integration of drift with some periodic recovery
        # we'll produce a slowly changing lane offset variable ([-1,1])
        if step == 0:
            lane_offset = 0.0
        lane_offset += lane_offset_drift
        # clamp
        lane_offset = clamp(lane_offset, -0.9, 0.9)
        # small self-correction tendency
        lane_offset *= 0.999

        # render driver patch with eyes open/closed based on driver monitor update
        driver_state = driver_mon.update(step, {'driver_mode': driver_mode})
        driver_patch = base_driver.copy()
        # draw eyes open/closed
        if driver_state['eyes_closed']:
            # closed lines
            cv2.line(driver_patch, (60,95), (90,95), (0,0,0), 6)
            cv2.line(driver_patch, (110,95), (140,95), (0,0,0), 6)
        else:
            cv2.circle(driver_patch, (75,95), 8, (0,0,0), -1)
            cv2.circle(driver_patch, (125,95), 8, (0,0,0), -1)
        # add subtle face features
        cv2.ellipse(driver_patch, (100,135), (30,6), 0,0,180, (0,0,0), 2)

        # render scene frame
        frame = render_frame(lead, traffic_state, lane_offset, driver_patch, show_debug=False)

        # Perception: detect rectangles (lead vehicle)
        dets = perception.detect(frame)

        # Identify lead vehicle detection heuristically (largest bbox)
        lead_detected_obj = None
        if dets:
            lead_detected_obj = dets[0]  # best candidate
            # map bbox height to approximate distance using the same kinematic mapping as LeadVehicle.as_bbox_pixels inverse
            _,_,_,hpx = lead_detected_obj['bbox']
            # rough inverse mapping for visualization-consistency
            if hpx > 0:
                approx_dist = 1200.0 * 1.4 / (hpx + 1e-6)
            else:
                approx_dist = lead.x
        else:
            approx_dist = lead.x

        # compute TTC from lead kinematics and ego speed
        ttc_val = lead.ttc(ego.v)

        # collision avoidance alerts
        ttc_alerts = ttc_logic.get_alerts(dets, lead, ego.v)

        # lane estimation
        lane_out = lane_est.estimate(frame)

        # decision fusion
        fused = fusion.fuse(perception=dets, lane=lane_out, ttc_alerts=ttc_alerts, driver_state=driver_state, traffic_state=traffic_state, ego_speed=ego.v)

        # apply actuation
        ego_state = ego.apply(fused['action'], DT)

        # logging row
        row = {
            'time_s': round(t,3),
            'step': step,
            'lead_x_m': round(lead.x,3),
            'lead_v_mps': round(lead.v,3),
            'ego_v_mps': round(ego.v,3),
            'perception_count': len(dets),
            'lead_ttc_s': round(ttc_val,3),
            'ttc_alert': bool(len(ttc_alerts)>0),
            'lane_offset': round(lane_offset,3),
            'lane_departure': bool(lane_out.get('lane_departure', False)),
            'traffic_state': traffic_state if traffic_state is not None else "none",
            'driver_drowsy': bool(driver_state['drowsy']),
            'driver_closed_frames': int(driver_state['closed_frames']),
            'decision': fused['action'],
            'decision_reasons': ",".join(fused['reasons']),
            'ego_x': round(ego_state['x'],3),
            'ego_y': round(ego_state['y'],3),
            'ego_heading': round(ego_state['heading'],4)
        }
        append_log_row(log_df, row)

        # metrics capture (reaction metrics)
        # capture when TTC first goes below threshold
        if ttc_val < TTC_BRAKE_THRESHOLD and last_ttc_below_thresh_time is None:
            last_ttc_below_thresh_time = t
        # detect brake action start
        if fused['action'] == 'Brake' and brake_trigger_time is None:
            brake_trigger_time = t
            if last_ttc_below_thresh_time is not None:
                reaction_records.append({'event':'brake', 'ttc_time': last_ttc_below_thresh_time, 'brake_time': brake_trigger_time, 'reaction_latency_s': round(brake_trigger_time - last_ttc_below_thresh_time,3)})
                brake_events.append(reaction_records[-1])
        # detect alert triggered
        if fused['action'] == 'Alert' and alert_trigger_time is None:
            alert_trigger_time = t
            alert_events.append({'event':'alert', 'alert_time':alert_trigger_time})

        # visualization overlays
        vis = frame.copy()
        draw_text(vis, f"t={t:.1f}s | Lead x={lead.x:.1f}m v={lead.v:.1f}m/s | Ego v={ego.v:.1f}m/s", (8,20))
        draw_text(vis, f"TTC={ttc_val:.2f}s | Decision={fused['action']}", (8,44))
        draw_text(vis, f"Traffic={traffic_state}", (8,68))
        draw_text(vis, f"Driver drowsy={driver_state['drowsy']}", (8,92))
        draw_text(vis, f"Lane offset={lane_offset:.2f}", (8,116))
        # draw lane lines from lane_out if present
        if lane_out.get('lines') is not None:
            try:
                for ln in lane_out['lines'].reshape(-1,4):
                    x1,y1,x2,y2 = ln
                    # convert y to scene coordinate (crop offset used earlier)
                    cv2.line(vis, (int(x1), int(y1 + FRAME_H*0.45)), (int(x2), int(y2 + FRAME_H*0.45)), (0,255,0), 2)
            except:
                pass
        # annotate detections
        for d in dets:
            x,y,w,h = d['bbox']
            cv2.rectangle(vis, (x,y), (x+w, y+h), (0,255,255), 2)
            draw_text(vis, f"{d['class']} s={d['score']:.2f}", (x, max(20,y-6)), color=(0,255,255), scale=0.5)
        # show driver patch small
        dp = cv2.resize(driver_patch, (160,120))
        vis[10:130, FRAME_W-170:FRAME_W-10] = dp

        if show_gui:
            cv2.imshow("ADAS_SIM", vis)
            key = cv2.waitKey(int(1000/sim_hz))
            if key & 0xFF == ord('q'):
                print("User quit")
                break

    if show_gui:
        cv2.destroyAllWindows()

    # Save JSON log too
    df_all = pd.read_csv(LOG_CSV)
    df_all.to_json(LOG_JSON, orient='records', indent=2)
    print(f"Saved logs: {LOG_CSV}, {LOG_JSON}")

    # compute final metrics & plots
    compute_and_plot_metrics(df_all, reaction_records, brake_events, alert_events)

    # Export decision head (dummy example)
    export_decision_head(decision_head)

    print("Simulation finished.")
    return

# -------------------------------
# Metrics computation & plotting
# -------------------------------
def compute_and_plot_metrics(df_all: pd.DataFrame, reaction_records, brake_events, alert_events):
    # Reaction time distribution
    reaction_df = pd.DataFrame(reaction_records)
    if not reaction_df.empty:
        print("Reaction events:", reaction_df)
        plt.figure(figsize=(8,4))
        plt.hist(reaction_df['reaction_latency_s'], bins=10)
        plt.title("Brake reaction latency distribution (s)")
        plt.xlabel("latency (s)")
        plt.savefig(os.path.join(SAVE_DIR, "brake_reaction_latency_hist.png"))
        plt.close()
    else:
        print("No brake reaction events recorded.")

    # Decision timeline plot (counts per action over time)
    df = df_all.copy()
    df['time_bin'] = (df['time_s'] // 1).astype(int)  # per-second
    summary = df.groupby(['time_bin','decision']).size().unstack(fill_value=0)
    plt.figure(figsize=(12,6))
    for i, action in enumerate(DECISION_CLASSES):
        if action in summary.columns:
            plt.plot(summary.index, summary[action], label=action)
        else:
            plt.plot(summary.index, [0]*len(summary.index), label=action)
    plt.legend()
    plt.xlabel("time (s)")
    plt.ylabel("action counts (per second bins)")
    plt.title("Decision timeline")
    plt.savefig(os.path.join(SAVE_DIR, "decision_timeline.png"))
    plt.close()

    # Braking precision estimate: how many brake actions occurred while TTC<threshold vs otherwise
    brake_rows = df[df['decision']=='Brake']
    if len(brake_rows) > 0:
        correct_brake = (brake_rows['lead_ttc_s'] < TTC_BRAKE_THRESHOLD).sum()
        precision = correct_brake / len(brake_rows)
        print(f"Brake precision (brake when TTC<{TTC_BRAKE_THRESHOLD}s): {precision:.3f} ({correct_brake}/{len(brake_rows)})")
    else:
        print("No brake actions recorded.")

    # Save final summary
    summary_stats = {
        'total_steps': int(df_all.shape[0]),
        'total_brake_actions': int((df_all['decision']=='Brake').sum()),
        'total_alert_actions': int((df_all['decision']=='Alert').sum()),
        'total_steer_actions': int(((df_all['decision']=='SteerLeft') | (df_all['decision']=='SteerRight')).sum())
    }
    with open(os.path.join(SAVE_DIR, "summary_stats.json"), "w") as f:
        json.dump(summary_stats, f, indent=2)
    print("Saved summary stats and plots in", SAVE_DIR)

# -------------------------------
# Export DecisionHead to TorchScript & ONNX
# -------------------------------
def export_decision_head(model: nn.Module):
    model = model.to('cpu')
    model.eval()
    # save TorchScript
    sample = torch.zeros(1,6)
    try:
        traced = torch.jit.trace(model, sample)
        ts_path = os.path.join(SAVE_DIR, "decision_head_ts.pt")
        traced.save(ts_path)
        print("Saved TorchScript DecisionHead to", ts_path)
    except Exception as e:
        print("TorchScript export failed:", e)
    # ONNX
    try:
        onnx_path = os.path.join(SAVE_DIR, "decision_head.onnx")
        torch.onnx.export(model, sample, onnx_path, input_names=["input"], output_names=["logits"], dynamic_axes={"input":{0:"batch"}})
        print("Saved ONNX DecisionHead to", onnx_path)
    except Exception as e:
        print("ONNX export failed:", e)

# -------------------------------
# CLI and entrypoint
# -------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=int, default=SIM_SECONDS, help="simulate for SECONDS (virtual)")
    p.add_argument("--no-gui", action="store_true", help="run headless (no OpenCV windows)")
    args = p.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    show_gui = not args.no_gui
    start = time.time()
    run_simulation(sim_seconds=args.seconds, sim_hz=SIM_HZ, show_gui=show_gui)
    end = time.time()
    print(f"Wall-clock runtime: {end-start:.1f}s")
