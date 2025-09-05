import pyrealsense2 as rs
import numpy as np
import cv2
import serial
import time
from filterpy.kalman import KalmanFilter

# === Constants ===
SERIAL_PORT = '/dev/ttyACM0'
BAUD_RATE = 115200
IMAGE_WIDTH = 640
PWM_BASE = 1500
PWM_MIN = 1400
PWM_MAX = 1600
FRAME_CENTER_X = IMAGE_WIDTH // 2

# === PID Controller Parameters ===
Kp = 0.4
Ki = 0.01
Kd = 0.2
error_integral = 0
prev_error = 0

# === Failsafe ===
FAILSAFE_TIMEOUT = 2.0  # seconds
last_line_time = time.time()

# === Kalman Filter Setup ===
kf = KalmanFilter(dim_x=2, dim_z=1)
kf.x = np.array([[FRAME_CENTER_X], [0.]])  # initial position and velocity
kf.F = np.array([[1., 1.],
                 [0., 1.]])  # state transition matrix
kf.H = np.array([[1., 0.]])  # measurement function
kf.P *= 1000.  # covariance matrix
kf.R = 10  # measurement noise
kf.Q = np.array([[1, 0],
                 [0, 1]]) * 0.01  # process noise

# === Serial ===
ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
time.sleep(2)

# === RealSense ===
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, IMAGE_WIDTH, 480, rs.format.bgr8, 30)
pipeline.start(config)

print("🟢 Line following started...")

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue

        color_image = np.asanyarray(color_frame.get_data())
        gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)

        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 50, minLineLength=50, maxLineGap=30)

        if lines is not None:
            x1, y1, x2, y2 = lines[0][0]
            cv2.line(color_image, (x1, y1), (x2, y2), (0, 255, 0), 2)

            raw_center = (x1 + x2) // 2
            kf.predict()
            kf.update(raw_center)
            filtered_center = int(kf.x[0][0])

            # PID control
            error = filtered_center - FRAME_CENTER_X
            error_integral += error
            error_derivative = error - prev_error
            prev_error = error

            adjust = Kp * error + Ki * error_integral + Kd * error_derivative

            left_pwm = int(np.clip(PWM_BASE - adjust, PWM_MIN, PWM_MAX))
            right_pwm = int(np.clip(PWM_BASE + adjust, PWM_MIN, PWM_MAX))

            command = f"{left_pwm},{right_pwm}\n"
            ser.write(command.encode())

            last_line_time = time.time()
            cv2.putText(color_image, f"Err: {error} Adj: {int(adjust)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        else:
            # === Failsafe Stop if line is missing ===
            if time.time() - last_line_time > FAILSAFE_TIMEOUT:
                print("🛑 No line detected – STOP")
                ser.write(b"1500,1500\n")
                error_integral = 0
                prev_error = 0

        cv2.imshow("Line Detection", color_image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pipeline.stop()
    ser.close()
    cv2.destroyAllWindows()
