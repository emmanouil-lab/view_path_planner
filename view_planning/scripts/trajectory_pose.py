#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import math
import tf
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped


def wrap_pi(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


class LoopTrajectoryPoseNode(object):
    """
    Publishes PoseStamped on /uav1/trajectory_pose for the planner.
    It does NOT command the drone.

    Position follows the same waypoint path.
    Yaw follows direction of motion (atan2(dy, dx)) like a passive base.
    Optional 180deg flip via param ~yaw_flip_180.
    """

    def __init__(self):
        rospy.init_node("trajectory_pose")

        # Parameters
        self.z_ref   = rospy.get_param("~z_ref", 1.5)
        self.speed   = rospy.get_param("~speed", 0.6)
        self.rate_hz = rospy.get_param("~rate", 20.0)

        self.odom_topic = rospy.get_param("~odom_topic", "/uav1/estimation_manager/odom_main")
        self.pose_topic = rospy.get_param("~pose_topic", "trajectory_pose")  # relative default (works with ns)

        # IMPORTANT: flip yaw by 180deg if your frame comes out reversed
        self.yaw_flip_180 = rospy.get_param("~yaw_flip_180", True)

        # State
        self.odom = None
        self.have_init_pose = False

        self.start_x = 0.0
        self.start_y = 0.0
        self.start_z = 0.0
        self.start_yaw = 0.0
        self.frame_id = ""

        self.waypoints_world = []
        self.current_segment = 0
        self.s_along_segment = 0.0

        # ROS I/O
        self.odom_sub = rospy.Subscriber(self.odom_topic, Odometry, self.odom_cb, queue_size=1)
        self.pose_pub = rospy.Publisher(self.pose_topic, PoseStamped, queue_size=1)

        self.rate = rospy.Rate(self.rate_hz)

    def odom_cb(self, msg):
        self.odom = msg

    def wait_for_odom(self):
        rospy.loginfo("[trajectory_pose] Waiting for odom on %s...", self.odom_topic)
        while not rospy.is_shutdown() and self.odom is None:
            rospy.sleep(0.05)
        rospy.loginfo("[trajectory_pose] Got first odom.")

    def init_start_pose_and_waypoints(self):
        pos = self.odom.pose.pose.position
        ori = self.odom.pose.pose.orientation

        self.start_x = pos.x
        self.start_y = pos.y
        self.start_z = pos.z

        quaternion = (ori.x, ori.y, ori.z, ori.w)
        _, _, self.start_yaw = tf.transformations.euler_from_quaternion(quaternion)

        self.frame_id = self.odom.header.frame_id
        rospy.loginfo("[trajectory_pose] Using frame_id from odom: %s", self.frame_id)

        if self.z_ref <= 0.0:
            self.z_ref = self.start_z

        # Waypoints in BODY frame
        wp_body = [
            (0.0, 0.0),
            (13.0, 0.0),
            (13.0, 1.0),
            (16.0, 1.0),
            (22.0, 1.0),
            (23.0, 10.0),
            (25.0, 10.0),
            (25.0, 10.0),
            (28.0, 10.0),
            (28.0, 15.0),
            (28.0, 24.0),
            (28.0, 24.0),
            (20.0, 22.0),
            (-10.0, 22.0),
            (-13.0, 15.0),
            (-13.0, 2.0),
            (-8.0, 2.0),
            (-5.0, -4.0),
            (-2.0, -4.0),
            (0.0, 0.0),
        ]

        # Convert to WORLD frame using start pose + start_yaw
        cos_y = math.cos(self.start_yaw)
        sin_y = math.sin(self.start_yaw)

        self.waypoints_world = []
        for (bx, by) in wp_body:
            wx = self.start_x + cos_y * bx - sin_y * by
            wy = self.start_y + sin_y * bx + cos_y * by
            self.waypoints_world.append((wx, wy))

        rospy.loginfo("[trajectory_pose] Generated %d waypoints.", len(self.waypoints_world))

        self.current_segment = 0
        self.s_along_segment = 0.0
        self.have_init_pose = True

    def run(self):
        self.wait_for_odom()
        self.init_start_pose_and_waypoints()

        dt = 1.0 / self.rate_hz

        while not rospy.is_shutdown():
            if not self.have_init_pose:
                self.rate.sleep()
                continue

            i = self.current_segment
            j = i + 1
            if j >= len(self.waypoints_world):
                rospy.loginfo("[trajectory_pose] Finished waypoints.")
                break

            x0, y0 = self.waypoints_world[i]
            x1, y1 = self.waypoints_world[j]

            dx = x1 - x0
            dy = y1 - y0
            seg_len = math.hypot(dx, dy)

            if seg_len < 1e-6:
                self.current_segment = j
                self.s_along_segment = 0.0
                self.rate.sleep()
                continue

            self.s_along_segment += self.speed * dt
            if self.s_along_segment > seg_len:
                self.s_along_segment -= seg_len
                self.current_segment = j
                self.rate.sleep()
                continue

            t = self.s_along_segment / seg_len
            x_cmd = x0 + t * dx
            y_cmd = y0 + t * dy
            z_cmd = self.z_ref

            # yaw follows direction of motion
            yaw_cmd = math.atan2(dy, dx)

            # optional 180deg flip
            if self.yaw_flip_180:
                yaw_cmd = wrap_pi(yaw_cmd + math.pi)

            qx, qy, qz, qw = tf.transformations.quaternion_from_euler(0.0, 0.0, yaw_cmd)

            pose = PoseStamped()
            pose.header.stamp = rospy.Time.now()
            pose.header.frame_id = self.frame_id

            pose.pose.position.x = x_cmd
            pose.pose.position.y = y_cmd
            pose.pose.position.z = z_cmd

            pose.pose.orientation.x = qx
            pose.pose.orientation.y = qy
            pose.pose.orientation.z = qz
            pose.pose.orientation.w = qw

            self.pose_pub.publish(pose)
            self.rate.sleep()


if __name__ == "__main__":
    try:
        LoopTrajectoryPoseNode().run()
    except rospy.ROSInterruptException:
        pass
