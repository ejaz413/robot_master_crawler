#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist

class ObstacleAvoidance(Node):
    def __init__(self):
        super().__init__('obstacle_avoidance')

        self.scan_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        self.safe_distance = 0.5  # meters
        self.turn_speed = 0.5
        self.forward_speed = 1.0

    def scan_callback(self, msg: LaserScan):
        # Divide LiDAR scan into three sectors: left, front, right
        total = len(msg.ranges)
        third = total // 3

        left_sector = msg.ranges[0:third]         # Left 120 degrees
        front_sector = msg.ranges[third:2*third]  # Front 120 degrees
        right_sector = msg.ranges[2*third:]       # Right 120 degrees

        # Replace inf with a large number
        left_dist = min([r if r > 0 else 10.0 for r in left_sector])
        front_dist = min([r if r > 0 else 10.0 for r in front_sector])
        right_dist = min([r if r > 0 else 10.0 for r in right_sector])

        twist = Twist()

        if front_dist < self.safe_distance:
            # Obstacle in front: decide which way to turn
            if left_dist > right_dist:
                twist.angular.z = self.turn_speed  # Turn left
                self.get_logger().info(f"Obstacle ahead {front_dist:.2f}m - turning LEFT")
            else:
                twist.angular.z = -self.turn_speed  # Turn right
                self.get_logger().info(f"Obstacle ahead {front_dist:.2f}m - turning RIGHT")
        else:
            # Path clear: go forward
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
