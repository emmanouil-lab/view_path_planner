#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import rospy

from geometry_msgs.msg import PointStamped
from nav_msgs.msg import Odometry
from mrs_msgs.msg import TrajectoryReference, Reference

import tf2_ros
import tf2_geometry_msgs


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_quat(q) -> float:
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    )


class LookAtBVP_TrajYaw_TF:
    def __init__(self):
        rospy.init_node("look_at_best_view_point")

        self.uav = rospy.get_param("~uav_name", "uav1")

        # ✅ publish trajectories in MRS world frame
        self.control_frame = rospy.get_param("~control_frame", f"{self.uav}/world_origin")

        # topics
        self.odom_topic = rospy.get_param("~odom_topic", f"/{self.uav}/estimation_manager/odom_main")
        self.bvp_topic  = rospy.get_param("~best_view_topic", "/best_view_point")
        self.traj_topic = rospy.get_param("~traj_topic", f"/{self.uav}/control_manager/trajectory_reference")

        # rates/shape
        self.publish_hz = float(rospy.get_param("~publish_hz", 5.0))
        self.N = int(rospy.get_param("~N_points", 25))
        self.dt = float(rospy.get_param("~dt", 0.1))
        self.max_yaw_rate = math.radians(float(rospy.get_param("~max_yaw_rate_deg_s", 40.0)))
        self.min_xy_dist = float(rospy.get_param("~min_xy_dist", 0.05))

        self.input_id = 1

        self.have_odom = False
        self.have_bvp = False

        self.odom_frame = None
        self.x = self.y = self.z = 0.0
        self.yaw = 0.0

        self.bvp_msg = None

        # TF
        self.tf_buffer = tf2_ros.Buffer(cache_time=rospy.Duration(30.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        rospy.Subscriber(self.odom_topic, Odometry, self.cb_odom, queue_size=1)
        rospy.Subscriber(self.bvp_topic, PointStamped, self.cb_bvp, queue_size=1)

        self.pub_traj = rospy.Publisher(self.traj_topic, TrajectoryReference, queue_size=1)

        rospy.loginfo("[LOOK-AT-BVP] TrajectoryReference in control_frame=%s", self.control_frame)

    def cb_odom(self, msg: Odometry):
        p = msg.pose.pose.position
        self.x, self.y, self.z = p.x, p.y, p.z
        self.yaw = yaw_from_quat(msg.pose.pose.orientation)
        self.odom_frame = msg.header.frame_id
        self.have_odom = True

    def cb_bvp(self, msg: PointStamped):
        self.bvp_msg = msg
        self.have_bvp = True

    def transform_point(self, pt: PointStamped, target_frame: str) -> PointStamped:
        pt2 = PointStamped()
        pt2.header.frame_id = pt.header.frame_id
        pt2.header.stamp = rospy.Time(0)  # latest TF
        pt2.point = pt.point
        return self.tf_buffer.transform(pt2, target_frame, timeout=rospy.Duration(0.4))

    def build_heading_points(self, yaw0: float, yaw1: float, pos_ctrl):
        max_step = self.max_yaw_rate * self.dt
        yaw_curr = yaw0
        points = []

        for _ in range(self.N):
            e = wrap_pi(yaw1 - yaw_curr)
            step = max(-max_step, min(max_step, e))
            yaw_curr = wrap_pi(yaw_curr + step)

            pt = Reference()
            pt.position.x = pos_ctrl.point.x
            pt.position.y = pos_ctrl.point.y
            pt.position.z = pos_ctrl.point.z
            pt.heading = yaw_curr
            points.append(pt)

        return points

    def run(self):
        rate = rospy.Rate(self.publish_hz)

        while not rospy.is_shutdown():
            if not (self.have_odom and self.have_bvp and self.odom_frame):
                rate.sleep()
                continue

            # UAV position as PointStamped in odom frame
            uav_pt = PointStamped()
            uav_pt.header.frame_id = self.odom_frame
            uav_pt.point.x = self.x
            uav_pt.point.y = self.y
            uav_pt.point.z = self.z

            try:
                uav_ctrl = self.transform_point(uav_pt, self.control_frame)
                bvp_ctrl = self.transform_point(self.bvp_msg, self.control_frame)
            except Exception as e:
                rospy.logwarn_throttle(1.0, "TF transform to %s failed: %s", self.control_frame, str(e))
                rate.sleep()
                continue

            dx = bvp_ctrl.point.x - uav_ctrl.point.x
            dy = bvp_ctrl.point.y - uav_ctrl.point.y
            if math.hypot(dx, dy) < self.min_xy_dist:
                rate.sleep()
                continue

            yaw_target = math.atan2(dy, dx)

            traj = TrajectoryReference()
            traj.header.stamp = rospy.Time.now()
            traj.header.frame_id = self.control_frame

            traj.input_id = self.input_id
            traj.use_heading = True
            traj.fly_now = True
            traj.loop = False
            traj.dt = self.dt

            traj.points = self.build_heading_points(self.yaw, yaw_target, uav_ctrl)

            self.pub_traj.publish(traj)
            self.input_id += 1

            rospy.loginfo_throttle(0.5, "yaw=%.3f target=%.3f err=%.3f frame=%s",
                                  self.yaw, yaw_target, wrap_pi(yaw_target - self.yaw), self.control_frame)

            rate.sleep()


if __name__ == "__main__":
    LookAtBVP_TrajYaw_TF().run()







