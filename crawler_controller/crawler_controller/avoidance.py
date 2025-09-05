#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist
import math

class ObstacleAvoidance(Node):
    def __init__(self):
        super().__init__('obstacle_avoidance')

        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        self.safe_distance = 0.30  # 30 cm
        self.forward_speed = 1.0   # forward speed when path is clear

    def scan_callback(self, msg: LaserScan):
        n = len(msg.ranges)
        if n == 0:
            return

        # Take middle third as "front"
        front_ranges = msg.ranges[n // 3 : 2 * n // 3]

        # Remove invalid readings (inf, NaN)
        valid = [r for r in front_ranges if math.isfinite(r)]
        if not valid:
            return

        min_distance = min(valid)

        twist = Twist()
        if min_distance < self.safe_distance:
            # 🚫 Hard stop: no forward, no turn
            twist.linear.x = 0.0
            twist.angular.z = 0.0
            self.get_logger().info(
                f"Obstacle at {min_distance:.2f} m (< 0.30 m) → STOP")
        else:
            # ✅ Path clear: go forward
            twist.linear.x = self.forward_speed
            twist.angular.z = 0.0

        self.cmd_pub.publish(twist)

def main():
    rclpy.init()
    node = ObstacleAvoidance()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
