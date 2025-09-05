#!/usr/bin/env python3
import numpy as np
import cv2
import time
import serial
import os
from filterpy.kalman import KalmanFilter
import pyrealsense2 as rs

# === Parameters ===
SERIAL_PORT = '/dev/ttyACM0'
BAUD_RATE = 115200
IMAGE_WIDTH, IMAGE_HEIGHT = 640, 480
FRAME_CENTER_X = IMAGE_WIDTH // 2

PWM_BASE = 1500
PWM_MIN = 1400
PWM_MAX = 1600

Kp, Ki, Kd = 0.4, 0.01, 0.2
error_integral = 0
prev_error = 0

FAILSAFE_TIMEOUT = 2.0
last_edge_time = time.time()
saved = False

# === Kalman Filter ===
kf = KalmanFilter(dim_x=2, dim_z=1)
kf.x = np.array([[FRAME_CENTER_X], [0.]])
kf.F = np.array([[1., 1.], [0., 1.]])
kf.H = np.array([[1., 0.]])
kf.P *= 1000.
kf.R = 10
kf.Q = np.array([[1, 0], [0, 1]]) * 0.01

# === Output folders ===
os.makedirs("saved_edges_green", exist_ok=True)
csv_path = "saved_edges_green/edge_data.csv"
if not os.path.exists(csv_path):
    with open(csv_path, "w") as f:
        f.write("timestamp,center_x\n")

# === Serial (Arduino) ===
ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
time.sleep(2)

# === RealSense camera ===
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, IMAGE_WIDTH, IMAGE_HEIGHT, rs.format.bgr8, 30)
pipeline.start(config)

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue

        # Get color image
        color_image = np.asanyarray(color_frame.get_data())

        # Grayscale → Blur → Canny
        gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 10, 60)

        # Find contours (edge lines)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        edge_lines = color_image.copy()
        cv2.drawContours(edge_lines, contours, -1, (0, 255, 0), 2)

        # Show detected edge overlay
        cv2.imshow("Detected Edge Lines", edge_lines)

        # Estimate center
        M = cv2.moments(edges)
        center_x = int(M["m10"] / M["m00"]) if M["m00"] > 0 else None

        if center_x is not None:
            if not saved:
                timestamp = int(time.time())
                filename = f"saved_edges_green/edge_{timestamp}.png"
                cv2.imwrite(filename, edge_lines)
                with open(csv_path, "a") as f:
                    f.write(f"{timestamp},{center_x}\n")
                print(f"📸 Saved: {filename}")
                print(f"📄 center_x = {center_x}")
                saved = True
                last_edge_time = time.time()

            kf.predict()
            kf.update(center_x)
            filtered_center = int(kf.x[0][0])
        else:
            kf.predict()
            filtered_center = int(kf.x[0][0])

        if time.time() - last_edge_time > 2.0:
            saved = False

        # PID control
        error = filtered_center - FRAME_CENTER_X
        error_integral += error
        error_derivative = error - prev_error
        prev_error = error
        adjust = Kp * error + Ki * error_integral + Kd * error_derivative

        if abs(error) > 300 or (time.time() - last_edge_time > FAILSAFE_TIMEOUT):
            left_pwm = right_pwm = 1500
        else:
            left_pwm = 1500 #int(np.clip(PWM_BASE - adjust, PWM_MIN, PWM_MAX))
            right_pwm = 1500 #int(np.clip(PWM_BASE + adjust, PWM_MIN, PWM_MAX))

        command = f"{left_pwm},{right_pwm}\n"
        ser.write(command.encode())

        # Show final output
        display = edge_lines.copy()
        cv2.line(display, (FRAME_CENTER_X, 0), (FRAME_CENTER_X, IMAGE_HEIGHT), (255, 0, 0), 1)
        cv2.circle(display, (filtered_center, 400), 5, (0, 0, 255), -1)
        cv2.putText(display, f"Err: {error}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        cv2.imshow("Edge Tracker Output", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pipeline.stop()
    ser.close()
    cv2.destroyAllWindows()
