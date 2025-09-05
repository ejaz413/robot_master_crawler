#!/usr/bin/env python3
import pyrealsense2 as rs
import numpy as np
import cv2
import math

# =================== Tunables ===================
W, H, FPS = 640, 480, 30

# ROI: search band where the boundary lives
ROI_TOP = 300            # set so the boundary is inside (rows ROI_TOP..H-1)

# Edge & Hough
CANNY_MED_SCALE_LO = 0.66
CANNY_MED_SCALE_HI = 1.33
HOUGH_THRESH = 30        # accumulator threshold
MIN_SPAN_FRAC_STRICT = 0.65  # strict pass: >= 65% of image width
MIN_SPAN_FRAC_LOOSE  = 0.45  # fallback: >= 45% of image width
MAX_GAP = 25
ANGLE_LIMIT_DEG = 12.0   # near-horizontal

# Depth step (semantic check)
USE_DEPTH_STEP = True
EXPECT_FLOOR_DEEPER = True  # True: pixels BELOW line are farther than ABOVE
DEPTH_JUMP_MM = 50.0
STEP_SAMPLE_OFFSET = 3
STEP_NUM_SAMPLES = 60

# Smoothing
EMA_ALPHA = 0.25
# ================================================

ema_angle = None
ema_offset = None

def auto_canny(u8_img: np.ndarray) -> np.ndarray:
    med = float(np.median(u8_img))
    low = int(max(0, CANNY_MED_SCALE_LO * med))
    high = int(min(255, CANNY_MED_SCALE_HI * med))
    return cv2.Canny(u8_img, low, high)

def depth_step_ok(line, depth_roi_u16, depth_scale_m) -> (bool, float):
    x1, y1, x2, y2 = line
    xs = np.linspace(x1, x2, STEP_NUM_SAMPLES).astype(np.int32)
    ys = np.linspace(y1, y2, STEP_NUM_SAMPLES).astype(np.int32)
    h, w = depth_roi_u16.shape
    steps = []
    for x, y in zip(xs, ys):
        if 0 <= x < w:
            ya = np.clip(y - STEP_SAMPLE_OFFSET, 0, h - 1)
            yb = np.clip(y + STEP_SAMPLE_OFFSET, 0, h - 1)
            da = depth_roi_u16[ya, x]; db = depth_roi_u16[yb, x]
            if da > 0 and db > 0:
                steps.append((float(db) - float(da)) * depth_scale_m * 1000.0)  # mm
    if len(steps) < max(8, STEP_NUM_SAMPLES // 4):
        return False, 0.0
    med = float(np.median(np.array(steps, dtype=np.float32)))
    if EXPECT_FLOOR_DEEPER:
        return med >= DEPTH_JUMP_MM, med
    else:
        return med <= -DEPTH_JUMP_MM, med

def choose_line(lines, roi_w, depth_roi_u16, depth_scale_m,
                min_span_frac, require_depth_step=True):
    """Pick the top-most, long, near-horizontal line. Optionally require depth step."""
    if lines is None:
        return None, []
    min_len = int(min_span_frac * roi_w)
    candidates = []
    best = None
    best_score = -1e9

    for l in lines:
        x1, y1, x2, y2 = l[0]
        length = int(np.hypot(x2 - x1, y2 - y1))
        if length < min_len:
            continue
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if abs(angle) > ANGLE_LIMIT_DEG:
            continue

        med_step = 0.0
        if USE_DEPTH_STEP and require_depth_step:
            ok, med_step = depth_step_ok((x1, y1, x2, y2), depth_roi_u16, depth_scale_m)
            if not ok:
                continue

        # Score: higher line preferred, then longer, then stronger step
        top_y = min(y1, y2)
        score = -float(top_y) + 0.02 * float(length) + 0.02 * abs(med_step)
        candidates.append((x1, y1, x2, y2, angle, med_step, score))

        if score > best_score:
            best_score = score
            best = (x1, y1, x2, y2, angle, med_step)

    return best, candidates

# ---------------- RealSense setup ----------------
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
profile = pipeline.start(config)
depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()

# Filters
decimation = rs.decimation_filter();      decimation.set_option(rs.option.filter_magnitude, 2)
depth2disp = rs.disparity_transform(True)
spatial = rs.spatial_filter();            spatial.set_option(rs.option.holes_fill, 2)
temporal = rs.temporal_filter()
disp2depth = rs.disparity_transform(False)
hole_fill = rs.hole_filling_filter(1)

print("Press 'q' to quit.")
try:
    while True:
        f = pipeline.wait_for_frames().get_depth_frame()
        if not f: 
            continue

        # Filtering pipeline
        f = decimation.process(f)
        f = depth2disp.process(f)
        f = spatial.process(f)
        f = temporal.process(f)
        f = disp2depth.process(f)
        f = hole_fill.process(f)

        d_small = np.asanyarray(f.as_depth_frame().get_data())
        depth_u16 = cv2.resize(d_small, (W, H), interpolation=cv2.INTER_NEAREST)

        # ROI band
        y0 = ROI_TOP
        roi_u16 = depth_u16[y0:H, :]
        roi_u8  = cv2.normalize(roi_u16, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # Smooth slightly for better edges
        roi_smooth = cv2.bilateralFilter(roi_u8, d=5, sigmaColor=50, sigmaSpace=5)

        # Edges & Hough
        edges = auto_canny(roi_smooth)
        lines = cv2.HoughLinesP(
            edges, rho=1, theta=np.pi/180, threshold=HOUGH_THRESH,
            minLineLength=int(MIN_SPAN_FRAC_STRICT * W), maxLineGap=MAX_GAP
        )

        # Visualization canvas (ROI)
        vis = cv2.cvtColor(roi_smooth, cv2.COLOR_GRAY2BGR)

        # Draw all raw Hough segments (thin yellow) to confirm detections
        if lines is not None:
            for l in lines:
                x1,y1,x2,y2 = l[0]
                cv2.line(vis, (x1,y1), (x2,y2), (0,255,255), 1)

        # 1) Strict selection (long + near-horizontal + depth step)
        chosen, cands = choose_line(lines, roi_smooth.shape[1], roi_u16, depth_scale,
                                    MIN_SPAN_FRAC_STRICT, require_depth_step=True)

        # 2) Fallback: relax depth-step (keep long + horizontal)
        if chosen is None:
            chosen, _ = choose_line(lines, roi_smooth.shape[1], roi_u16, depth_scale,
                                    MIN_SPAN_FRAC_STRICT, require_depth_step=False)

        # 3) Fallback: relax line length a bit
        if chosen is None:
            # run Hough again with slightly shorter minLineLength
            lines_loose = cv2.HoughLinesP(
                edges, rho=1, theta=np.pi/180, threshold=max(20, HOUGH_THRESH-10),
                minLineLength=int(MIN_SPAN_FRAC_LOOSE * W), maxLineGap=MAX_GAP+10
            )
            chosen, _ = choose_line(lines_loose, roi_smooth.shape[1], roi_u16, depth_scale,
                                    MIN_SPAN_FRAC_LOOSE, require_depth_step=False)

        # Final draw & report
        if chosen is not None:
            x1, y1, x2, y2, angle_deg, step_med = chosen

            # Draw chosen line in GREEN (this is what you want)
            cv2.line(vis, (x1,y1), (x2,y2), (0,255,0), 3)
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            cv2.circle(vis, (cx,cy), 5, (0,0,255), -1)

            # offset vs ROI center
            img_cx = roi_smooth.shape[1] // 2
            offset_px = cx - img_cx

            # EMA smoothing
            ema_angle  = angle_deg if ema_angle  is None else (1-EMA_ALPHA)*ema_angle  + EMA_ALPHA*angle_deg
            ema_offset = offset_px if ema_offset is None else (1-EMA_ALPHA)*ema_offset + EMA_ALPHA*offset_px

            step_str = f"{step_med:.0f}mm" if USE_DEPTH_STEP else "n/a"
            print(f"OK  Angle={ema_angle:+.2f}°  Offset={ema_offset:+.0f}px  (depth step≈{step_str})")
        else:
            print("No long horizontal boundary chosen. Tweak ROI_TOP / MIN_SPAN_FRAC / ANGLE_LIMIT_DEG / HOUGH_THRESH.")

        # Windows
        cv2.imshow("Edges", edges)              # white edges on black
        cv2.imshow("Detected Lines", vis)       # GREEN chosen line, YELLOW all Hough segments (ROI)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    pass
finally:
    pipeline.stop()
    cv2.destroyAllWindows()
