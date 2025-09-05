#!/usr/bin/env python3
import numpy as np
import cv2
import time
import serial
import os
from filterpy.kalman import KalmanFilter
import pyrealsense2 as rs

# === Params ===
SERIAL_PORT = '/dev/ttyACM0'
BAUD_RATE = 115200
WIDTH, HEIGHT = 640, 480
CENTER_X = WIDTH // 2

Kp, Ki, Kd = 0.4, 0.01, 0.2
err_integral = 0
prev_err = 0

PWM_BASE = 1500
PWM_MIN = 1400
PWM_MAX = 1600

FAILSAFE_TIMEOUT = 2.0
last_seen = time.time()
saved = False

# === Kalman filter
kf = KalmanFilter(dim_x=2, dim_z=1)
kf.x = np.array([[CENTER_X], [0.]])
kf.F = np.array([[1., 1.], [0., 1.]])
kf.H = np.array([[1., 0.]])
kf.P *= 1000.
kf.R = 10
kf.Q = np.array([[1, 0], [0, 1]]) * 0.01

# === Output dir
os.makedirs("saved_horizontal", exist_ok=True)
log_file = "saved_horizontal/horizontals.csv"
if not os.path.exists(log_file):
    with open(log_file, "w") as f:
        f.write("timestamp,center_x\n")

# === Serial (Arduino)
ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
time.sleep(2)

# === RealSense setup
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, 30)
pipeline.start(config)

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue
        color = np.asanyarray(color_frame.get_data())

        # Preprocessing
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        blur = cv2.GaussianBlur(enhanced, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)

        # Hough lines
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=50, maxLineGap=20)
        display = color.copy()
        center_x = None
        sum_x = 0
        count = 0

        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
                if abs(angle) < 10:  # horizontal lines only
                    cv2.line(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    avg_x = (x1 + x2) // 2
                    sum_x += avg_x
                    count += 1

        if count > 0:
            center_x = sum_x // count
            last_seen = time.time()
            if not saved:
                ts = int(time.time())
                cv2.imwrite(f"saved_horizontal/edge_{ts}.png", display)
                with open(log_file, "a") as f:
                    f.write(f"{ts},{center_x}\n")
                print(f"📸 Saved horizontal edge at {center_x}")
                saved = True
        else:
            if time.time() - last_seen > 1.0:
                saved = False

        # Kalman update
        if center_x is not None:
            kf.predict()
            kf.update(center_x)
        else:
            kf.predict()
        filtered_x = int(kf.x[0][0])

        # PID control
        error = filtered_x - CENTER_X
        err_integral += error
        err_deriv = error - prev_err
        prev_err = error
        adjust = Kp * error + Ki * err_integral + Kd * err_deriv

        # Failsafe
        if time.time() - last_seen > FAILSAFE_TIMEOUT:
            left = right = 1500
        else:
            left = int(np.clip(PWM_BASE - adjust, PWM_MIN, PWM_MAX))
            right = int(np.clip(PWM_BASE + adjust, PWM_MIN, PWM_MAX))

        # Send to Arduino
        command = f"{left},{right}\n"
        ser.write(command.encode())

        # Show
        cv2.line(display, (CENTER_X, 0), (CENTER_X, HEIGHT), (255, 0, 0), 1)
        cv2.circle(display, (filtered_x, HEIGHT - 40), 5, (0, 0, 255), -1)
        cv2.putText(display, f"Err: {error}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.imshow("Edge Tracker Output", display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pipeline.stop()
    ser.close()
    cv2.destroyAllWindows()
