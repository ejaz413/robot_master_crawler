#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
import serial

class MotorControl(Node):
    def __init__(self):
        super().__init__('motor_control')
        self.subscription = self.create_subscription(Twist, '/cmd_vel', self.callback, 10)
        self.ser = serial.Serial('/dev/ttyACM0', 115200, timeout=1)

    def callback(self, msg):
        # Convert linear.x and angular.z to left/right microsecond commands
        base = 1500
        scale = 500  # 500 µs = full speed

        left_us = base - scale * (msg.linear.x - msg.angular.z)
        right_us = base + scale * (msg.linear.x + msg.angular.z)

        # Constrain to 1000–2000 µs
        left_us = max(1000, min(2000, int(left_us)))
        right_us = max(1000, min(2000, int(right_us)))

        command = f"{left_us},{right_us}\n"
        self.ser.write(command.encode())
        self.get_logger().info(f"Sent: {command.strip()}")

def main():
    rclpy.init()
    motor_control = MotorControl()
    rclpy.spin(motor_control)
    motor_control.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
