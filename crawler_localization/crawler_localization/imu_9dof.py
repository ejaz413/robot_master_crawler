#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_srvs.srv import Trigger
import smbus2
import math
import time
import json
import os

# --- I2C and register definitions ---
I2C_BUS = 7
MPU_ADDR = 0x68
MAG_ADDR = 0x0C

PWR_MGMT_1 = 0x6B
ACCEL_XOUT_H = 0x3B
GYRO_XOUT_H = 0x43
INT_PIN_CFG = 0x37
GYRO_CONFIG = 0x1B
ACCEL_CONFIG = 0x1C
CONFIG = 0x1A
AK8963_ST1 = 0x02
AK8963_XOUT_L = 0x03
AK8963_CNTL = 0x0A

bus = smbus2.SMBus(I2C_BUS)

# --- Read helpers ---
def read_word(reg):
    high = bus.read_byte_data(MPU_ADDR, reg)
    low = bus.read_byte_data(MPU_ADDR, reg + 1)
    val = (high << 8) | low
    if val >= 0x8000:
        val = -((65535 - val) + 1)
    return val

def read_mag():
    status = bus.read_byte_data(MAG_ADDR, AK8963_ST1)
    if not (status & 0x01):
        return None
    data = bus.read_i2c_block_data(MAG_ADDR, AK8963_XOUT_L, 6)
    mx = (data[1] << 8) | data[0]
    my = (data[3] << 8) | data[2]
    mz = (data[5] << 8) | data[4]
    if mx >= 0x8000: mx -= 65536
    if my >= 0x8000: my -= 65536
    if mz >= 0x8000: mz -= 65536
    bus.read_byte_data(MAG_ADDR, 0x09)
    return mx, my, mz

# --- Initialize MPU & Magnetometer ---
def init_mpu():
    bus.write_byte_data(MPU_ADDR, PWR_MGMT_1, 0x00)
    bus.write_byte_data(MPU_ADDR, GYRO_CONFIG, 0x00)   # ±250°/s
    bus.write_byte_data(MPU_ADDR, ACCEL_CONFIG, 0x00)  # ±2g
    bus.write_byte_data(MPU_ADDR, CONFIG, 0x03)        # LPF
    bus.write_byte_data(MPU_ADDR, INT_PIN_CFG, 0x02)   # bypass
    time.sleep(0.01)
    bus.write_byte_data(MAG_ADDR, AK8963_CNTL, 0x00)
    time.sleep(0.01)
    bus.write_byte_data(MAG_ADDR, AK8963_CNTL, 0x16)   # 16-bit, 100Hz
    time.sleep(0.01)

# --- Kalman Filter Class ---
class KalmanAngle:
    def __init__(self, Q_angle=0.001, Q_bias=0.003, R_measure=0.03):
        self.Q_angle = Q_angle
        self.Q_bias = Q_bias
        self.R_measure = R_measure
        self.angle = 0.0
        self.bias = 0.0
        self.rate = 0.0
        self.P = [[0,0],[0,0]]

    def get_angle(self, new_angle, new_rate, dt):
        # Predict
        self.rate = new_rate - self.bias
        self.angle += dt * self.rate

        # Update error covariance
        self.P[0][0] += dt * (dt*self.P[1][1] - self.P[1][0] - self.P[0][1] + self.Q_angle)
        self.P[0][1] -= dt * self.P[1][1]
        self.P[1][0] -= dt * self.P[1][1]
        self.P[1][1] += self.Q_bias * dt

        # Kalman gain
        S = self.P[0][0] + self.R_measure
        K = [self.P[0][0]/S, self.P[1][0]/S]

        # Update angle and bias
        y = new_angle - self.angle
        self.angle += K[0] * y
        self.bias += K[1] * y

        P00_temp = self.P[0][0]
        P01_temp = self.P[0][1]

        self.P[0][0] -= K[0] * P00_temp
        self.P[0][1] -= K[0] * P01_temp
        self.P[1][0] -= K[1] * P00_temp
        self.P[1][1] -= K[1] * P01_temp

        return self.angle

# --- Unified IMU Node ---
class IMUKalmanNode(Node):
    def __init__(self):
        super().__init__('imu_kalman_9dof')
        self.pub = self.create_publisher(Imu, '/imu/data', 10)
        self.timer = self.create_timer(0.02, self.loop)  # 50 Hz

        # Orientation offsets (for reset)
        self.offset_roll = 0.0
        self.offset_pitch = 0.0
        self.offset_yaw = 0.0
        self.zero_requested = False

        # Magnetometer calibration
        self.cal_offsets = [0, 0, 0]
        self.cal_scales = [1, 1, 1]
        self.cal_file = 'mag_calibration.json'
        self.load_calibration()

        # Services
        self.create_service(Trigger, 'reset_orientation', self.handle_reset_orientation)
        self.create_service(Trigger, 'calibrate_mag', self.handle_calibrate_mag)

        # Initialize IMU
        init_mpu()
        self.kalmanX = KalmanAngle()
        self.kalmanY = KalmanAngle()
        self.last_time = time.time()

    # --- Calibration loading ---
    def load_calibration(self):
        if os.path.exists(self.cal_file):
            with open(self.cal_file, 'r') as f:
                cal = json.load(f)
                self.cal_offsets = cal['offsets']
                self.cal_scales = cal['scales']
            self.get_logger().info("Loaded magnetometer calibration.")
        else:
            self.get_logger().warn("No magnetometer calibration file found. Using raw data.")

    # --- Reset orientation service ---
    def handle_reset_orientation(self, request, response):
        self.zero_requested = True
        response.success = True
        response.message = "Orientation reset requested."
        self.get_logger().info("Orientation will be reset on next reading.")
        return response

    # --- Magnetometer calibration service ---
    def handle_calibrate_mag(self, request, response):
        self.get_logger().info("Starting magnetometer calibration (rotate sensor 30 sec)...")
        duration = 30
        start = time.time()

        mag_min = [float('inf')] * 3
        mag_max = [float('-inf')] * 3

        while time.time() - start < duration:
            mag = read_mag()
            if mag:
                for i in range(3):
                    mag_min[i] = min(mag_min[i], mag[i])
                    mag_max[i] = max(mag_max[i], mag[i])
            time.sleep(0.05)

        offsets = [(mag_max[i] + mag_min[i]) / 2 for i in range(3)]
        scales = [(mag_max[i] - mag_min[i]) / 2 for i in range(3)]

        with open(self.cal_file, 'w') as f:
            json.dump({'offsets': offsets, 'scales': scales}, f, indent=4)

        self.load_calibration()  # Reload immediately
        response.success = True
        response.message = "Magnetometer calibration complete."
        self.get_logger().info("Calibration complete and loaded.")
        return response

    # --- Main loop ---
    def loop(self):
        dt = time.time() - self.last_time
        self.last_time = time.time()

        # --- Read accelerometer ---
        ax = read_word(ACCEL_XOUT_H) / 16384.0
        ay = read_word(ACCEL_XOUT_H+2) / 16384.0
        az = read_word(ACCEL_XOUT_H+4) / 16384.0

        # --- Read gyroscope ---
        gx = read_word(GYRO_XOUT_H) / 131.0
        gy = read_word(GYRO_XOUT_H+2) / 131.0
        gz = read_word(GYRO_XOUT_H+4) / 131.0

        # --- Compute roll/pitch from accel ---
        roll_acc = math.degrees(math.atan2(ay, az))
        pitch_acc = math.degrees(math.atan2(-ax, math.sqrt(ay*ay + az*az)))

        # --- Kalman filter roll/pitch ---
        roll = self.kalmanX.get_angle(roll_acc, gx, dt)
        pitch = self.kalmanY.get_angle(pitch_acc, gy, dt)

        # --- Magnetometer yaw ---
        mag = read_mag()
        yaw = 0.0
        if mag:
            mx, my, mz = mag
            # Apply calibration
            mx = (mx - self.cal_offsets[0]) / self.cal_scales[0]
            my = (my - self.cal_offsets[1]) / self.cal_scales[1]
            mz = (mz - self.cal_offsets[2]) / self.cal_scales[2]
            mx /= 4912.0
            my /= 4912.0
            mz /= 4912.0

            roll_rad = math.radians(roll)
            pitch_rad = math.radians(pitch)
            xh = mx * math.cos(pitch_rad) + my * math.sin(roll_rad) * math.sin(pitch_rad) + mz * math.cos(roll_rad) * math.sin(pitch_rad)
            yh = my * math.cos(roll_rad) - mz * math.sin(roll_rad)
            yaw = math.atan2(-yh, xh)

        # --- Handle orientation reset ---
        yaw_deg = math.degrees(yaw)
        if self.zero_requested:
            self.offset_roll = roll
            self.offset_pitch = pitch
            self.offset_yaw = yaw_deg
            self.zero_requested = False
            self.get_logger().info("Orientation zeroed.")

        roll -= self.offset_roll
        pitch -= self.offset_pitch
        yaw_deg -= self.offset_yaw

        # Normalize yaw
        if yaw_deg > 180:
            yaw_deg -= 360
        elif yaw_deg < -180:
            yaw_deg += 360

        yaw = math.radians(yaw_deg)

        # --- Quaternion conversion ---
        qx, qy, qz, qw = self.euler_to_quaternion(
            math.radians(roll), math.radians(pitch), yaw
        )

        # --- Publish IMU message ---
        imu_msg = Imu()
        imu_msg.header.stamp = self.get_clock().now().to_msg()
        imu_msg.header.frame_id = "imu_link"

        imu_msg.orientation.x = qx
        imu_msg.orientation.y = qy
        imu_msg.orientation.z = qz
        imu_msg.orientation.w = qw

        self.pub.publish(imu_msg)

    def euler_to_quaternion(self, roll, pitch, yaw):
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        cp = math.cos(pitch * 0.5)
        sp = math.sin(pitch * 0.5)
        cr = math.cos(roll * 0.5)
        sr = math.sin(roll * 0.5)

        qw = cr * cp * cy + sr * sp * sy
        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy
        return qx, qy, qz, qw

def main():
    rclpy.init()
    node = IMUKalmanNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
