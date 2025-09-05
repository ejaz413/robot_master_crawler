#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Imu, LaserScan
import tkinter as tk
from math import atan2, asin, degrees

class RobotGUI(Node):
    def __init__(self):
        super().__init__('robot_gui')

        # Publisher for motor commands
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        # Subscribers for IMU and LiDAR
        self.create_subscription(Imu, '/imu/data', self.imu_callback, 10)
        self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)

        # Variables
        self.speed = 0.3
        self.turn_speed = 0.5
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
        self.obstacle = False
        

        # Tkinter UI
        self.root = tk.Tk()
        self.root.title("Robot Control GUI")

        # IMU Display
        self.imu_label = tk.Label(self.root, text="IMU: Roll=0.00, Pitch=0.00, Yaw=0.00", font=("Arial", 14))
        self.imu_label.pack(pady=10)

        # Obstacle Display
        self.obstacle_label = tk.Label(self.root, text="Obstacle: CLEAR", font=("Arial", 16), bg="green", fg="white")
        self.obstacle_label.pack(pady=10, fill="x")

        # Speed Slider
        tk.Label(self.root, text="Speed", font=("Arial", 12)).pack()
        self.speed_slider = tk.Scale(self.root, from_=0.1, to=1.0, resolution=0.1, orient=tk.HORIZONTAL)
        self.speed_slider.set(self.speed)
        self.speed_slider.pack()

        # Control Buttons
        control_frame = tk.Frame(self.root)
        control_frame.pack(pady=10)

        tk.Button(control_frame, text="Forward", width=10, command=self.forward).grid(row=0, column=1)
        tk.Button(control_frame, text="Left", width=10, command=self.left).grid(row=1, column=0)
        tk.Button(control_frame, text="Stop", width=10, command=self.stop).grid(row=1, column=1)
        tk.Button(control_frame, text="Right", width=10, command=self.right).grid(row=1, column=2)
        tk.Button(control_frame, text="Backward", width=10, command=self.backward).grid(row=2, column=1)

        # Periodic updates
        self.update_ui()

    # --- Motor Control Functions ---
    def forward(self):
        self.send_cmd(1, 0)

    def backward(self):
        self.send_cmd(-1, 0)

    def left(self):
        self.send_cmd(0, 1)

    def right(self):
        self.send_cmd(0, -1)

    def stop(self):
        self.send_cmd(0, 0)

    def send_cmd(self, linear, angular):
        self.speed = self.speed_slider.get()
        msg = Twist()
        msg.linear.x = linear * self.speed
        msg.angular.z = angular * self.turn_speed
        self.cmd_pub.publish(msg)

    # --- IMU Callback ---
    def imu_callback(self, msg: Imu):
        # Convert quaternion to roll, pitch, yaw
        q = msg.orientation
        sinr_cosp = 2 * (q.w * q.x + q.y * q.z)
        cosr_cosp = 1 - 2 * (q.x * q.x + q.y * q.y)
        self.roll = atan2(sinr_cosp, cosr_cosp)

        sinp = 2 * (q.w * q.y - q.z * q.x)
        if abs(sinp) >= 1:
            self.pitch = (3.14159/2) * (sinp/abs(sinp))  # use 90° if out of range
        else:
            self.pitch = asin(sinp)

        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        self.yaw = atan2(siny_cosp, cosy_cosp)

    # --- LiDAR Callback ---
    def scan_callback(self, msg: LaserScan):
        # Check if any obstacle is closer than 0.5 m
        min_distance = min([r for r in msg.ranges if r > 0.0])
        self.obstacle = min_distance < 0.5

    # --- Update UI ---
    def update_ui(self):
        # Update IMU label
        #self.imu_label.config(
          #  text=f"IMU: Roll={self.roll:.2f}, Pitch={self.pitch:.2f}, Yaw={self.yaw:.2f}"
        #)
        self.imu_label.config(
            text=f"IMU: Roll={degrees(self.roll):.1f}°, Pitch={degrees(self.pitch):.1f}°, Yaw={degrees(self.yaw):.1f}°"
        )


        # Update obstacle label
        if self.obstacle:
            self.obstacle_label.config(text="Obstacle: DETECTED", bg="red")
        else:
            self.obstacle_label.config(text="Obstacle: CLEAR", bg="green")

        # Schedule next update
        self.root.after(200, self.update_ui)

    def run(self):
        self.root.mainloop()

def main():
    rclpy.init()
    gui_node = RobotGUI()

    # Run Tkinter in main thread, ROS2 in background
    from threading import Thread
    def ros_spin():
        rclpy.spin(gui_node)
    Thread(target=ros_spin, daemon=True).start()

    gui_node.run()
    gui_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
