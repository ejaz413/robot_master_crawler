#!/usr/bin/env python3

import pyrealsense2 as rs
import numpy as np
import cv2
import serial
import time

# Serial to Arduino
ser = serial.Serial('/dev/ttyACM0', 115200)
time.sleep(2)

# RealSense config
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
pipeline.start(config)

# Tuning params
BASE_PWM = 1600
K_OFFSET = 1.5  # per px
K_ANGLE = 1.0   # per deg

try:
    while True:
        frames = pipeline.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        if not depth_frame:
            continue

        depth_image = np.asanyarray(depth_frame.get_data())
        norm = cv2.normalize(depth_image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        roi = norm[240:480, :]
        blur = cv2.medianBlur(roi, 5)
        equalized = cv2.equalizeHist(blur)
        edges = cv2.Canny(equalized, 30, 100)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=20,
                                minLineLength=150, maxLineGap=20)

        output = cv2.cvtColor(equalized, cv2.COLOR_GRAY2BGR)
        line_angle = None
        line_offset = None

        if lines is not None:
            best_line = max(lines, key=lambda l: np.hypot(l[0][2]-l[0][0], l[0][3]-l[0][1]))
            x1, y1, x2, y2 = best_line[0]
            line_angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            line_center_x = int((x1 + x2) / 2)
            image_center_x = roi.shape[1] // 2
            line_offset = line_center_x - image_center_x

            # Draw line
            cv2.line(output, (x1,y1), (x2,y2), (0,255,0), 3)
            cv2.circle(output, (line_center_x, (y1+y2)//2), 5, (0,0,255), -1)
            print(f"Angle: {line_angle:.2f}, Offset: {line_offset}")

            # === Movement Logic ===
            correction = K_OFFSET * line_offset + K_ANGLE * line_angle
            left_pwm = int(BASE_PWM - correction)
            right_pwm = int(BASE_PWM + correction)
            left_pwm = np.clip(left_pwm, 1400, 1600)
            right_pwm = np.clip(right_pwm, 1400, 1600)

            cmd = f"{left_pwm},{right_pwm}\n"
            ser.write(cmd.encode())
            print(f"Sent: {cmd.strip()}")

        # Show
        cv2.imshow("ROI", roi)
        cv2.imshow("Edges", edges)
        cv2.imshow("Detected Lines", output)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    ser.write(b"1500,1500\n")  # Stop on exit
    ser.close()
