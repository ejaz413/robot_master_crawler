#!/usr/bin/env python3
import pyrealsense2 as rs
import numpy as np
import cv2
import math
import time

# ================= User Tunables =================
W, H, FPS = 640, 480, 30

ROI_Y0 = 240                 # bottom half (rows 240..479)
ANGLE_GATE_DEG = 15.0        # accept near-horizontal lines only
MIN_LINE_LEN = 180           # reject short segments (pixels)

# Smoothing
EMA_ALPHA = 0.25             # 0..1 (higher = faster response)

# Robot (differential) params — ADJUST to your platform
BASE_WIDTH_M = 0.30          # wheel-to-wheel distance (meters)
FWD_SPEED_MPS = 0.20         # nominal forward speed (m/s)
MAX_WHEEL_MPS = 0.40         # speed clamp (m/s)

# Control gains — start conservative, then tune
# Goal: move parallel to the line and keep the line centered horizontally in the ROI
K_THETA = 1.20               # [rad^-1] yaw gain from line angle (radians)
K_OFFSET = 0.80              # [1/m] yaw gain from lateral offset (meters)

# Pixel -> meter (rough) for lateral error in image bottom band (tune on-site)
PIX_TO_M = 0.0020            # ~2 mm per pixel (example; measure and tune)

# Lost-line handling
MAX_MISSED_FRAMES = 20       # after this, controller goes into "search" oscillation
SEARCH_OMEGA = 0.3           # rad/s slow yaw to search when line is lost
# =================================================

# State for smoothing & tracking
ema_angle_deg = None
ema_offset_px = None
missed = 0
t_prev = time.time()

# ---- RealSense setup ----
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
pipeline.start(config)

def auto_canny(u8):
    med = float(np.median(u8))
    lo = int(max(0, 0.66 * med))
    hi = int(min(255, 1.33 * med))
    return cv2.Canny(u8, lo, hi)

def choose_line(lines, roi_w):
    """Pick the longest, near-horizontal, top-most line."""
    if lines is None:
        return None
    best = None
    best_score = -1e9
    for L in lines:
        x1, y1, x2, y2 = L[0]
        length = math.hypot(x2 - x1, y2 - y1)
        if length < MIN_LINE_LEN:
            continue
        angle_deg = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if abs(angle_deg) > ANGLE_GATE_DEG:
            continue
        top_y = min(y1, y2)
        # Prefer higher (smaller y) and longer
        score = -float(top_y) + 0.02 * length
        if score > best_score:
            best_score = score
            best = (x1, y1, x2, y2, angle_deg)
    return best

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

print("Press 'q' to quit.")
try:
    while True:
        frames = pipeline.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        if not depth_frame:
            continue

        depth_u16 = np.asanyarray(depth_frame.get_data())
        norm = cv2.normalize(depth_u16, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # --- ROI ---
        roi = norm[ROI_Y0:H, :]
        roi_color = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)

        # --- Edges & lines ---
        blur = cv2.medianBlur(roi, 5)
        eq = cv2.equalizeHist(blur)
        edges = auto_canny(eq)

        lines = cv2.HoughLinesP(edges, 1, np.pi/180,
                                threshold=20, minLineLength=MIN_LINE_LEN, maxLineGap=20)
        chosen = choose_line(lines, roi.shape[1])

        # --- Tracking / control ---
        have_line = chosen is not None
        if have_line:
            missed = 0
            x1, y1, x2, y2, angle_deg = chosen

            # center of the detected line (ROI coords)
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            img_cx = roi.shape[1] // 2
            offset_px = cx - img_cx

            # EMA smoothing
            ema_angle_deg  = angle_deg if ema_angle_deg  is None else (1-EMA_ALPHA)*ema_angle_deg  + EMA_ALPHA*angle_deg
            ema_offset_px  = offset_px if ema_offset_px  is None else (1-EMA_ALPHA)*ema_offset_px  + EMA_ALPHA*offset_px

            # Draw line & center
            cv2.line(roi_color, (x1, y1), (x2, y2), (0,255,0), 3)
            cv2.circle(roi_color, (cx, cy), 5, (0,0,255), -1)

            # ---- Controller (parallel to line) ----
            # Heading error: we want robot to be PARALLEL to the line => target heading = line angle.
            theta_err_rad = math.radians(ema_angle_deg)   # robot should rotate to match this slope

            # Lateral error: keep the line centered horizontally (positive = line center to right)
            offset_m = ema_offset_px * PIX_TO_M

            # Desired yaw rate (rad/s)
            omega = K_THETA * theta_err_rad + K_OFFSET * offset_m

            # Differential wheel speeds
            v = FWD_SPEED_MPS
            v_r = v + (BASE_WIDTH_M/2.0) * omega
            v_l = v - (BASE_WIDTH_M/2.0) * omega

            # Clamp
            v_r = clamp(v_r, -MAX_WHEEL_MPS, MAX_WHEEL_MPS)
            v_l = clamp(v_l, -MAX_WHEEL_MPS, MAX_WHEEL_MPS)

            # --- Replace prints with your motor commands ---
            print(f"[TRACK] ang={ema_angle_deg:+.2f}°  off={ema_offset_px:+.0f}px "
                  f"=> omega={omega:+.2f} rad/s | vL={v_l:+.2f} m/s, vR={v_r:+.2f} m/s")

            # Overlay text
            cv2.putText(roi_color, f"ang={ema_angle_deg:+.2f} deg  off={ema_offset_px:+.0f} px",
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            cv2.putText(roi_color, f"vL={v_l:+.2f} m/s  vR={v_r:+.2f} m/s",
                        (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        else:
            missed += 1
            cv2.putText(roi_color, "NO LINE", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

            # Simple search behavior: rotate slowly in place while moving slowly forward
            if missed > MAX_MISSED_FRAMES:
                v = 0.10
                omega = SEARCH_OMEGA * (1 if (missed // 30) % 2 == 0 else -1)
                v_r = v + (BASE_WIDTH_M/2.0) * omega
                v_l = v - (BASE_WIDTH_M/2.0) * omega
                v_r = clamp(v_r, -MAX_WHEEL_MPS, MAX_WHEEL_MPS)
                v_l = clamp(v_l, -MAX_WHEEL_MPS, MAX_WHEEL_MPS)
                print(f"[SEARCH] vL={v_l:+.2f} m/s, vR={v_r:+.2f} m/s")
                cv2.putText(roi_color, "SEARCHING...", (10, 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

        # --- Show windows ---
        cv2.imshow("Normalized ROI", roi)
        cv2.imshow("Edges", edges)
        cv2.imshow("Detected Lines + Control", roi_color)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
