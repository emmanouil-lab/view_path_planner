#!/usr/bin/env python3

import time

import cv2
import rospy
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image

try:
    import torch
    torch.set_num_threads(4)
except ImportError:
    torch = None

from ultralytics import YOLO


class Yolo26RosbagTest:
    def __init__(self):
        self.image_topic = rospy.get_param("~image_topic", "/camera/color/image_raw")
        self.model_path = rospy.get_param("~model_path", "yolo26n.pt")
        self.imgsz = int(rospy.get_param("~imgsz", 320))
        self.conf = float(rospy.get_param("~conf", 0.4))
        self.max_hz = float(rospy.get_param("~max_hz", 5.0))
        self.debug_topic = rospy.get_param("~debug_topic", "/yolo26/debug_image")

        self.bridge = CvBridge()
        self.debug_pub = rospy.Publisher(self.debug_topic, Image, queue_size=1)

        rospy.loginfo("Loading Ultralytics model: %s", self.model_path)
        self.model = YOLO(self.model_path)

        self.min_period = 1.0 / self.max_hz if self.max_hz > 0.0 else 0.0
        self.last_infer_time = 0.0
        self.last_report_time = time.time()
        self.frames_this_second = 0
        self.detections_this_second = 0

        self.sub = rospy.Subscriber(
            self.image_topic, Image, self.image_callback, queue_size=1, buff_size=2**24
        )

        rospy.loginfo(
            "YOLO26 rosbag test listening on %s, publishing debug images on %s",
            self.image_topic,
            self.debug_topic,
        )

    def image_callback(self, msg):
        now = time.time()
        if self.min_period > 0.0 and (now - self.last_infer_time) < self.min_period:
            self.report_if_needed(now)
            return
        self.last_infer_time = now

        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except CvBridgeError as exc:
            rospy.logwarn_throttle(1.0, "cv_bridge conversion failed: %s", exc)
            return

        try:
            results = self.model.predict(
                source=bgr,
                imgsz=self.imgsz,
                conf=self.conf,
                classes=[0],
                verbose=False,
            )
        except Exception as exc:
            rospy.logerr_throttle(1.0, "YOLO inference failed: %s", exc)
            return

        debug = bgr.copy()
        detections = 0
        if results:
            boxes = results[0].boxes
            if boxes is not None:
                for box in boxes:
                    detections += 1
                    xyxy = box.xyxy[0].detach().cpu().numpy()
                    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
                    score = float(box.conf[0].detach().cpu().item()) if box.conf is not None else 0.0
                    cv2.rectangle(debug, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        debug,
                        "person {:.2f}".format(score),
                        (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )

        try:
            debug_msg = self.bridge.cv2_to_imgmsg(debug, encoding="bgr8")
            debug_msg.header = msg.header
            self.debug_pub.publish(debug_msg)
        except CvBridgeError as exc:
            rospy.logwarn_throttle(1.0, "debug image conversion failed: %s", exc)

        self.frames_this_second += 1
        self.detections_this_second += detections
        self.report_if_needed(now)

    def report_if_needed(self, now):
        elapsed = now - self.last_report_time
        if elapsed < 1.0:
            return

        fps = self.frames_this_second / elapsed if elapsed > 0.0 else 0.0
        rospy.loginfo(
            "YOLO26 inference FPS: %.2f, detections: %d",
            fps,
            self.detections_this_second,
        )
        self.frames_this_second = 0
        self.detections_this_second = 0
        self.last_report_time = now


def main():
    rospy.init_node("yolo26_rosbag_test")
    Yolo26RosbagTest()
    rospy.spin()


if __name__ == "__main__":
    main()
