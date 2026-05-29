#!/usr/bin/env python3
import rospy
import tf2_ros
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped

parent = "odom"
child  = "uav1/fcu"

br = None

def cb(msg: Odometry):
    global br
    t = TransformStamped()
    t.header.stamp = msg.header.stamp
    t.header.frame_id = parent
    t.child_frame_id = child

    t.transform.translation.x = msg.pose.pose.position.x
    t.transform.translation.y = msg.pose.pose.position.y
    t.transform.translation.z = msg.pose.pose.position.z

    t.transform.rotation = msg.pose.pose.orientation
    br.sendTransform(t)

if __name__ == "__main__":
    rospy.init_node("odom_to_fcu_tf")
    parent = rospy.get_param("~parent", parent)
    child  = rospy.get_param("~child", child)
    odom_topic = rospy.get_param("~odom_topic", "/rtabmap/odom")

    br = tf2_ros.TransformBroadcaster()
    rospy.Subscriber(odom_topic, Odometry, cb, queue_size=10)
    rospy.spin()
