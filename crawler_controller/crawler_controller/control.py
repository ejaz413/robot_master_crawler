#!/usr/bin/env python3
import pyrealsense2 as rs
import numpy as np
import cv2
import serial
import time

# === Parameters ===
SERIAL_PORT = '/dev/ttyACM0'
BAUD_RATE = 115200
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
PWM_BASE = 1500
PWM_MIN = 1400
PWM_MAX = 1600
Kp = 0.3  # Proportional gain for turning

# === Serial to Arduino ===
ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
time.sleep(2)  # Give time for Arduino reset

# === RealSense Setup ===
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, IMAGE_WIDTH, IMAGE_HEIGHT, rs.format.bgr8, 30)
pipeline.start(config)

print("Line following started... Press 'q' to quit.")

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue

        # Convert to numpy array
        color_image = np.asanyarray(color_frame.get_data())

        # Preprocess
        gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)

        # Hough Line Detection
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50, minLineLength=50, maxLineGap=30)

        if lines is not None:
            # Use the first line detected
            x1, y1, x2, y2 = lines[0][0]
            cv2.line(color_image, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Compute line center
            line_center_x = (x1 + x2) // 2
            frame_center_x = IMAGE_WIDTH // 2
            error = line_center_x - frame_center_x

            # Control logic
            adjust = int(Kp * error)
            left_pwm = np.clip(PWM_BASE - adjust, PWM_MIN, PWM_MAX)
            right_pwm = np.clip(PWM_BASE + adjust, PWM_MIN, PWM_MAX)

            # Send to Arduino
            command = f"{int(left_pwm)},{int(right_pwm)}\n"
            ser.write(command.encode())
            print(f"Line at {line_center_x}, Error: {error}, Sent: {command.strip()}")

        else:
            # No line found → stop
            ser.write(b"1500,1500\n")
            print("No line detected, stopping.")

        # Show preview
        cv2.imshow("Line Detection", color_image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pipeline.stop()
    ser.close()
    cv2.destroyAllWindows()
