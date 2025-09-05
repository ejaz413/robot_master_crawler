#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
import serial

class LidarControlNode(Node):
    def __init__(self):
        super().__init__('lidar_control_node')

        # Subscribe to LiDAR data
        self.subscription = self.create_subscription(
            LaserScan,
            '/scan',
            self.listener_callback,
            10)
        
        # Setup Arduino serial communication
        try:
            self.arduino = serial.Serial('/dev/ttyACM0', 115200, timeout=1)
            self.get_logger().info("Serial connection to Arduino established.")
        except serial.SerialException as e:
            self.get_logger().error(f"Failed to connect to Arduino: {e}")
            self.arduino = None
        
        self.last_cmd = ""

    def send_to_arduino(self, cmd):
        if self.arduino is None:
            return

        if cmd != self.last_cmd:
            try:
                self.arduino.write((cmd + '\n').encode())
                self.get_logger().info(f"Sent: {cmd}")
                self.last_cmd = cmd
            except serial.SerialException as e:
                self.get_logger().error(f"Failed to send to Arduino: {e}")

    def listener_callback(self, msg):
        if self.arduino is None:
            return

        ranges = msg.ranges
        angle_min = msg.angle_min
        angle_increment = msg.angle_increment

        front_angles = range(-30, 31)  # Check -30° to +30°
        obstacle_found = False

        for deg in front_angles:
            rad = deg * 3.14159 / 180
            index = int((rad - angle_min) / angle_increment)

            if 0 <= index < len(ranges):
                dist = ranges[index]

                # Skip invalid or too-close readings
                if dist == float('inf') or dist == 0.0 or dist < 0.3:
                    continue

                # Stop if obstacle is between 38 cm and 42 cm
                if 0.38 <= dist <= 0.42:
                    obstacle_found = True
                    break

        if obstacle_found:
            self.send_to_arduino("1500,1500")  # STOP
        else:
            self.send_to_arduino("1550,1450")  # FORWARD

def main(args=None):
    rclpy.init(args=args)
    node = LidarControlNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.arduino:
            node.arduino.close()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
