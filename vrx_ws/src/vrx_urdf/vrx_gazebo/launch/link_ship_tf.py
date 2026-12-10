#!/usr/bin/env python3
"""Connect each WAM-V into one TF tree so RViz can draw every hull.

Gazebo publishes ``<name>/odometry -> <name>``. robot_state_publisher
uses ``<name>/<name>/base_link``. Those frames are not connected, and
each ship has its own odometry frame name for the same world origin.
"""

import rclpy
from geometry_msgs.msg import Point, TransformStamped
from rclpy.node import Node
from tf2_msgs.msg import TFMessage
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

TRAIL_STEP = 0.5
TRAIL_WIDTH = 0.35
TRAIL_COLORS = {
    'wamv1': (0.15, 0.85, 0.25),
    'wamv2': (1.0, 0.45, 0.05),
    'wamv3': (0.95, 0.25, 0.75),
    'wamv4': (0.95, 0.85, 0.10),
}


class LinkShipFrames(Node):
    def __init__(self):
        super().__init__('link_ship_tf')
        self.broadcaster = StaticTransformBroadcaster(self)
        self.transforms = {}
        self.trails = {}
        self.trail_pub = self.create_publisher(MarkerArray, '/ship_trajectories', 10)
        self.create_subscription(TFMessage, '/tf', self.on_tf, 100)

    def on_tf(self, msg):
        added = False
        for transform in msg.transforms:
            parent = transform.header.frame_id
            child = transform.child_frame_id
            if not parent.endswith('/odometry'):
                continue
            name = parent[: -len('/odometry')]
            if child != name:
                continue
            added |= self.add('world', parent)
            added |= self.add(child, f'{name}/{name}/base_link')
            self.record_trail(name, transform)
        if added:
            self.broadcaster.sendTransform(list(self.transforms.values()))
            self.get_logger().info(
                'ship frames: ' + ', '.join(sorted(self.transforms))
            )

    def add(self, parent, child):
        key = f'{parent} -> {child}'
        if key in self.transforms:
            return False
        stamped = TransformStamped()
        stamped.header.frame_id = parent
        stamped.child_frame_id = child
        stamped.transform.rotation.w = 1.0
        self.transforms[key] = stamped
        return True

    def record_trail(self, name, transform):
        translation = transform.transform.translation
        points = self.trails.setdefault(name, [])
        if points:
            dx = translation.x - points[-1].x
            dy = translation.y - points[-1].y
            if dx * dx + dy * dy < TRAIL_STEP * TRAIL_STEP:
                return
        point = Point()
        point.x = translation.x
        point.y = translation.y
        point.z = translation.z
        points.append(point)
        self.publish_trails(transform.header.stamp)

    def publish_trails(self, stamp):
        markers = MarkerArray()
        for index, (name, points) in enumerate(sorted(self.trails.items())):
            color = TRAIL_COLORS.get(name, (0.4, 0.7, 1.0))
            marker = Marker()
            marker.header.frame_id = 'world'
            marker.header.stamp = stamp
            marker.ns = name
            marker.id = index
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.scale.x = TRAIL_WIDTH
            marker.color.r = color[0]
            marker.color.g = color[1]
            marker.color.b = color[2]
            marker.color.a = 1.0
            marker.points = points
            markers.markers.append(marker)
        self.trail_pub.publish(markers)


def main():
    rclpy.init()
    node = LinkShipFrames()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
