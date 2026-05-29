#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import numpy as np
import rospy

from nav_msgs.msg import Odometry
from geometry_msgs.msg import PointStamped
from rtabmap_msgs.msg import Info, MapGraph, RGBDImage

try:
    from cv_bridge import CvBridge
except Exception:
    CvBridge = None


# ----------------------------
# Helpers
# ----------------------------

def yaw_from_quat(q):
    # ROS ENU: yaw around +Z
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def quat_to_R(q):
    # Quaternion -> rotation matrix
    x, y, z, w = q.x, q.y, q.z, q.w
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n

    return np.array([
        [1 - 2 * (y * y + z * z),     2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),         1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),         2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=float)


# ----------------------------
# Planner
# ----------------------------

class RtabmapIglovPlanner:
    def __init__(self):
        rospy.init_node("rtabmap_iglov_planner")

        # ---- Frames / Topics
        self.world_frame = rospy.get_param("~world_frame", "odom")
        self.body_frame = rospy.get_param("~body_frame", "uav1/fcu")  # informational only

        self.odom_topic = rospy.get_param("~odom_topic", "/rtabmap/odom")
        self.info_topic = rospy.get_param("~info_topic", "/rtabmap/info")
        self.graph_topic = rospy.get_param("~graph_topic", "/rtabmap/mapGraph")
        self.rgbd_topic = rospy.get_param("~rgbd_topic", "/rtabmap/rgbd_image")

        self.out_topic = rospy.get_param("~out_topic", "/best_view_point")

        # ---- IGLOV-like sampling params
        self.step = float(rospy.get_param("~step", 0.4))
        self.horizon = int(rospy.get_param("~horizon", 10))
        self.grow_start = float(rospy.get_param("~grow_start", 1.8))
        self.anchor_count = int(rospy.get_param("~anchor_count", 3))
        self.anchor_step = float(rospy.get_param("~anchor_step", 0.4))

        # ---- Density only
        self.density_R = float(rospy.get_param("~density_radius", 2.0))

        # ---- Gating thresholds (localization quality)
        self.matches_min = float(rospy.get_param("~matches_min", 0.12))
        self.varlin_max = float(rospy.get_param("~varlin_max", 0.01))
        self.varang_max = float(rospy.get_param("~varang_max", 0.01))

        self.use_inliers_gate = bool(rospy.get_param("~use_inliers_gate", False))
        self.inliers_min = float(rospy.get_param("~inliers_min", 0.25))

        # ---- Hysteresis (avoid flapping GOOD/BAD)
        self.bad_hold_n = int(rospy.get_param("~bad_hold_n", 3))
        self.good_hold_n = int(rospy.get_param("~good_hold_n", 3))
        self._bad_count = 0
        self._good_count = 0
        self.recovery_mode = False

        # ---- Publish rate
        self.publish_hz = float(rospy.get_param("~publish_hz", 2.0))

        # ---- Logging knobs
        self.log_every_n_bad = int(rospy.get_param("~log_every_n_bad", 1))
        self.log_topk = int(rospy.get_param("~log_topk", 5))
        self._bad_pub_counter = 0

        # ---- Local information proxy (κρατάμε το RGBD κομμάτι γιατί το χρησιμοποιεί το relax gating)
        self.w_kp = float(rospy.get_param("~w_kp", 1.0))
        self.w_depth_valid = float(rospy.get_param("~w_depth_valid", 2.0))
        self.w_depth_var = float(rospy.get_param("~w_depth_var", 0.3))
        self.w_kp_spread = float(rospy.get_param("~w_kp_spread", 0.5))

        self.depth_min = float(rospy.get_param("~depth_min", 0.2))
        self.depth_max = float(rospy.get_param("~depth_max", 8.0))
        self.depth_unit = rospy.get_param("~depth_unit", "auto")

        # ---- Temporary gating relaxation in "new area"
        self.relax_enable = bool(rospy.get_param("~relax_enable", True))
        self.new_area_density_thresh = float(rospy.get_param("~new_area_density_thresh", 3.0))
        self.relax_duration = float(rospy.get_param("~relax_duration_sec", 2.0))
        self.relax_cooldown = float(rospy.get_param("~relax_cooldown_sec", 6.0))
        self.relax_matches_scale = float(rospy.get_param("~relax_matches_scale", 0.7))
        self.relax_var_scale = float(rospy.get_param("~relax_var_scale", 1.8))
        self.relax_need_info = float(rospy.get_param("~relax_need_info", 2.0))

        self.relax_until = rospy.Time(0)
        self.last_relax = rospy.Time(0)

        # ---- Optional: flip density sign (αν θες baseline, βάλτο False στο launch)
        self.flip_density_with_info = bool(rospy.get_param("~flip_density_with_info", False))
        self.flip_info_thresh = float(rospy.get_param("~flip_info_thresh", 4.0))

        # ---- State
        self.have_odom = False
        self.pos = np.zeros(3, dtype=float)
        self.yaw = 0.0

        self.have_info = False
        self.stats = {}

        self.have_graph = False
        self.graph_pts_odom = np.zeros((0, 3), dtype=float)

        self.have_rgbd = False
        self.local_info_score = 0.0
        self.local_metrics = {"N_kp": 0, "depth_valid": 0.0, "depth_var": 0.0, "kp_spread": 0.0}
        self.bridge = CvBridge() if CvBridge is not None else None

        self.last_best = None

        # ---- ROS I/O
        rospy.Subscriber(self.odom_topic, Odometry, self.cb_odom, queue_size=10)
        rospy.Subscriber(self.info_topic, Info, self.cb_info, queue_size=10)
        rospy.Subscriber(self.graph_topic, MapGraph, self.cb_graph, queue_size=2)
        rospy.Subscriber(self.rgbd_topic, RGBDImage, self.cb_rgbd, queue_size=2)

        self.pub = rospy.Publisher(self.out_topic, PointStamped, queue_size=10)

        rospy.loginfo(
            "[planner] ready (DENSITY-ONLY)\n"
            "  world_frame=%s body_frame=%s\n"
            "  odom=%s info=%s graph=%s rgbd=%s out=%s\n"
            "  step=%.3f horizon=%d grow_start=%.3f anchors=%d anchor_step=%.3f density_R=%.2f\n"
            "  gate: matches_min=%.3f varlin_max=%.3g varang_max=%.3g use_inliers_gate=%s\n"
            "  relax_enable=%s depth_unit=%s",
            self.world_frame, self.body_frame,
            self.odom_topic, self.info_topic, self.graph_topic, self.rgbd_topic, self.out_topic,
            self.step, self.horizon, self.grow_start, self.anchor_count, self.anchor_step, self.density_R,
            self.matches_min, self.varlin_max, self.varang_max, str(self.use_inliers_gate),
            str(self.relax_enable), str(self.depth_unit),
        )

    # ----------------------------
    # Callbacks
    # ----------------------------

    def cb_odom(self, msg: Odometry):
        p = msg.pose.pose.position
        self.pos = np.array([p.x, p.y, p.z], dtype=float)
        self.yaw = yaw_from_quat(msg.pose.pose.orientation)
        self.have_odom = True

    def cb_info(self, msg: Info):
        keys = msg.statsKeys
        vals = msg.statsValues
        if len(keys) != len(vals):
            return

        wanted = {
            "Odometry/InliersRatio/",
            "Odometry/MatchesRatio/",
            "Odometry/VarianceLin/",
            "Odometry/VarianceAng/",
        }

        s = {}
        for k, v in zip(keys, vals):
            if k in wanted:
                try:
                    s[k] = float(v)
                except Exception:
                    pass

        self.stats = s
        self.have_info = True

    def cb_graph(self, msg: MapGraph):
        # MapGraph poses are in "map" frame typically. Convert to odom using mapToOdom.
        t = msg.mapToOdom.translation
        q = msg.mapToOdom.rotation

        T = np.array([t.x, t.y, t.z], dtype=float)
        R = quat_to_R(q)

        pts = []
        for pose in msg.poses:
            p = pose.position
            p_map = np.array([p.x, p.y, p.z], dtype=float)
            p_odom = R.dot(p_map) + T
            pts.append(p_odom)

        if pts:
            self.graph_pts_odom = np.vstack(pts)
            self.have_graph = True

    # --- RGBD local info proxy (μένει για relax gating)

    def _kp_xy(self, kp):
        if hasattr(kp, "x") and hasattr(kp, "y"):
            return float(kp.x), float(kp.y)
        if hasattr(kp, "pt") and hasattr(kp.pt, "x") and hasattr(kp.pt, "y"):
            return float(kp.pt.x), float(kp.pt.y)
        return None

    def _depth_to_meters(self, D: np.ndarray) -> np.ndarray:
        if self.depth_unit == "m":
            return D
        if self.depth_unit == "mm":
            return D * 0.001
        # auto heuristic
        try:
            mx = float(np.nanmax(D))
            if mx > 100.0:
                return D * 0.001
        except Exception:
            pass
        return D

    def cb_rgbd(self, msg: RGBDImage):
        kps = []
        if hasattr(msg, "keyPoints"):
            kps = msg.keyPoints
        elif hasattr(msg, "key_points"):
            kps = msg.key_points

        N_kp = len(kps) if kps is not None else 0

        spread = 0.0
        if N_kp >= 5:
            pts = []
            for kp in kps:
                xy = self._kp_xy(kp)
                if xy is not None:
                    pts.append(xy)
            if len(pts) >= 5:
                P = np.array(pts, dtype=float)
                P = P - np.mean(P, axis=0, keepdims=True)
                C = np.cov(P.T)
                spread = float(np.trace(C))

        depth_valid = 0.0
        depth_var = 0.0
        if hasattr(msg, "depth") and (self.bridge is not None):
            try:
                d = self.bridge.imgmsg_to_cv2(msg.depth, desired_encoding="passthrough")
                D = np.array(d)

                if D.dtype != np.float32 and D.dtype != np.float64:
                    D = D.astype(np.float32)
                else:
                    D = D.astype(np.float32)

                D = self._depth_to_meters(D)

                mask = np.isfinite(D) & (D > self.depth_min) & (D < self.depth_max)
                total = int(D.size)
                valid = int(np.count_nonzero(mask))
                depth_valid = float(valid) / float(total) if total > 0 else 0.0
                if valid >= 50:
                    depth_var = float(np.var(D[mask]))
            except Exception:
                pass

        info = (
            self.w_kp * math.log1p(N_kp) +
            self.w_depth_valid * math.log1p(depth_valid) +
            self.w_depth_var * math.log1p(depth_var) +
            self.w_kp_spread * math.log1p(spread)
        )

        self.local_info_score = float(info)
        self.local_metrics = {
            "N_kp": int(N_kp),
            "depth_valid": float(depth_valid),
            "depth_var": float(depth_var),
            "kp_spread": float(spread),
        }
        self.have_rgbd = True

    # ----------------------------
    # Gating + hysteresis (+ relaxation)
    # ----------------------------

    def _maybe_trigger_relax(self):
        if not self.relax_enable:
            return

        now = rospy.Time.now()
        if now < self.relax_until:
            return

        if (now - self.last_relax).to_sec() < self.relax_cooldown:
            return

        dens_here = self.node_density(self.pos) if self.have_graph else 0.0
        new_area = (not self.have_graph) or (dens_here < self.new_area_density_thresh)
        enough_info = (self.have_rgbd and self.local_info_score >= self.relax_need_info)

        if new_area and enough_info:
            self.relax_until = now + rospy.Duration.from_sec(self.relax_duration)
            self.last_relax = now
            rospy.logwarn(
                "[planner] RELAX gating for %.1fs (dens_here=%.1f info=%.2f)",
                self.relax_duration, dens_here, self.local_info_score
            )

    def _compute_bad_localization(self):
        inl = self.stats.get("Odometry/InliersRatio/", 1.0)
        mat = self.stats.get("Odometry/MatchesRatio/", 1.0)
        vlin = self.stats.get("Odometry/VarianceLin/", 0.0)
        vang = self.stats.get("Odometry/VarianceAng/", 0.0)

        now = rospy.Time.now()
        matches_min = self.matches_min
        varlin_max = self.varlin_max
        varang_max = self.varang_max
        inliers_min = self.inliers_min

        relax_active = (now < self.relax_until)
        if relax_active:
            matches_min = self.matches_min * self.relax_matches_scale
            varlin_max = self.varlin_max * self.relax_var_scale
            varang_max = self.varang_max * self.relax_var_scale
            inliers_min = self.inliers_min * self.relax_matches_scale

        bad = (mat < matches_min) or (vlin > varlin_max) or (vang > varang_max)
        if self.use_inliers_gate:
            bad = bad or (inl < inliers_min)

        reasons = []
        if mat < matches_min:
            reasons.append("mat")
        if vlin > varlin_max:
            reasons.append("vlin")
        if vang > varang_max:
            reasons.append("vang")
        if self.use_inliers_gate and (inl < inliers_min):
            reasons.append("inl")
        if relax_active:
            reasons.append("RELAX")

        return bad, reasons, inl, mat, vlin, vang

    def _update_recovery_mode(self, bad_now: bool):
        if bad_now:
            self._bad_count += 1
            self._good_count = 0
        else:
            self._good_count += 1
            self._bad_count = 0

        if (not self.recovery_mode) and self._bad_count >= self.bad_hold_n:
            self.recovery_mode = True
            rospy.logwarn("[planner] ENTER recovery_mode (bad_count=%d)", self._bad_count)

        if self.recovery_mode and self._good_count >= self.good_hold_n:
            self.recovery_mode = False
            rospy.logwarn("[planner] EXIT recovery_mode (good_count=%d)", self._good_count)

    # ----------------------------
    # Scoring (DENSITY ONLY)
    # ----------------------------

    def node_density(self, p: np.ndarray) -> float:
        if (not self.have_graph) or self.graph_pts_odom.shape[0] == 0:
            return 0.0
        d = self.graph_pts_odom - p.reshape(1, 3)
        d2 = np.sum(d * d, axis=1)
        R2 = self.density_R * self.density_R
        return float(np.sum(d2 <= R2))

    def compute_best_view(self):
        best_score = -1e18
        best_p = None
        best_meta = None
        topk = []

        dens_sign = 1.0
        if self.flip_density_with_info and self.have_rgbd and (self.local_info_score >= self.flip_info_thresh):
            dens_sign = -1.0

        yaw_use = self.yaw
        fwd = np.array([math.cos(yaw_use), math.sin(yaw_use), 0.0], dtype=float)
        dir_search = np.array([-fwd[1], fwd[0], 0.0], dtype=float)

        for a in range(self.anchor_count):
            anchor = self.pos + fwd * (self.grow_start + a * self.anchor_step)

            for i in range(-self.horizon, self.horizon + 1):
                cand = anchor + dir_search * (i * self.step)
                dens = self.node_density(cand)

                score = dens_sign * dens

                meta = {
                    "score": float(score),
                    "dens": float(dens),
                    "dens_sign": float(dens_sign),
                    "a": int(a),
                    "i": int(i),
                    "cand": cand.copy(),
                }

                if score > best_score:
                    best_score = score
                    best_p = cand
                    best_meta = meta

                topk.append(meta)

        if best_p is None:
            best_p = self.pos + fwd * self.grow_start
            best_meta = {
                "score": float("-inf"),
                "dens": 0.0,
                "dens_sign": float(dens_sign),
                "a": 0,
                "i": 0,
                "cand": best_p.copy(),
            }

        topk.sort(key=lambda m: m["score"], reverse=True)
        topk = topk[:max(1, self.log_topk)]
        return best_p, float(best_score), best_meta, topk

    # ----------------------------
    # Publish
    # ----------------------------

    def publish_point(self, p: np.ndarray):
        msg = PointStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = self.world_frame
        msg.point.x = float(p[0])
        msg.point.y = float(p[1])
        msg.point.z = float(p[2])
        self.pub.publish(msg)

    # ----------------------------
    # Main loop
    # ----------------------------

    def spin(self):
        rate = rospy.Rate(self.publish_hz)

        while not rospy.is_shutdown():
            if not self.have_odom:
                rate.sleep()
                continue

            rospy.loginfo_throttle(
                2.0,
                "[planner] state odom=%s info=%s graph=%s graph_pts=%d rgbd=%s pos=(%.2f,%.2f,%.2f) yaw=%.1fdeg",
                str(self.have_odom), str(self.have_info), str(self.have_graph),
                int(self.graph_pts_odom.shape[0]) if self.have_graph else 0,
                str(self.have_rgbd),
                self.pos[0], self.pos[1], self.pos[2], math.degrees(self.yaw)
            )

            if not self.have_info:
                fwd = np.array([math.cos(self.yaw), math.sin(self.yaw), 0.0], dtype=float)
                p = self.pos + fwd * self.grow_start
                self.publish_point(p)
                rospy.logwarn_throttle(
                    1.0,
                    "[planner] no /rtabmap/info yet -> publishing forward point (%.2f,%.2f,%.2f)",
                    p[0], p[1], p[2]
                )
                rate.sleep()
                continue

            rospy.loginfo_throttle(
                1.0,
                "[planner] local_info=%.2f kp=%d depth_valid=%.2f dvar=%.3g spread=%.3g",
                self.local_info_score,
                self.local_metrics["N_kp"],
                self.local_metrics["depth_valid"],
                self.local_metrics["depth_var"],
                self.local_metrics["kp_spread"],
            )

            self._maybe_trigger_relax()

            bad_now, reasons, inl, mat, vlin, vang = self._compute_bad_localization()
            self._update_recovery_mode(bad_now)

            rospy.loginfo_throttle(
                0.5,
                "[planner] gate: bad_now=%s recovery=%s reasons=%s | inl=%.3g mat=%.3g vlin=%.3g vang=%.3g",
                str(bad_now), str(self.recovery_mode), ",".join(reasons) if reasons else "-",
                inl, mat, vlin, vang
            )

            if self.recovery_mode:
                p, score, meta, topk = self.compute_best_view()
                self.last_best = p
                self.publish_point(p)

                self._bad_pub_counter += 1
                do_log = (self._bad_pub_counter % max(1, self.log_every_n_bad) == 0)

                if do_log:
                    rospy.logwarn(
                        "[planner] RECOVERY best=(%.2f,%.2f,%.2f) score=%.2f | dens=%.1f(sign=%.0f) a=%d i=%d | graph_pts=%d info=%.2f",
                        p[0], p[1], p[2], score,
                        meta["dens"], meta["dens_sign"], meta["a"], meta["i"],
                        int(self.graph_pts_odom.shape[0]) if self.have_graph else 0,
                        self.local_info_score,
                    )

                    msg_lines = []
                    for k, m in enumerate(topk):
                        c = m["cand"]
                        msg_lines.append(
                            f"#{k+1}: sc={m['score']:.2f} dens={m['dens']:.1f}(s={m['dens_sign']:.0f}) a={m['a']} i={m['i']} "
                            f"cand=({c[0]:.2f},{c[1]:.2f},{c[2]:.2f})"
                        )
                    rospy.loginfo("[planner] topK:\n  " + "\n  ".join(msg_lines))

            else:
                if self.last_best is not None:
                    self.publish_point(self.last_best)
                    rospy.loginfo_throttle(
                        1.0,
                        "[planner] GOOD -> keep last_best (%.2f,%.2f,%.2f)",
                        self.last_best[0], self.last_best[1], self.last_best[2]
                    )
                else:
                    fwd = np.array([math.cos(self.yaw), math.sin(self.yaw), 0.0], dtype=float)
                    p = self.pos + fwd * self.grow_start
                    self.publish_point(p)
                    rospy.loginfo_throttle(
                        1.0,
                        "[planner] GOOD -> forward (%.2f,%.2f,%.2f)",
                        p[0], p[1], p[2]
                    )

            rate.sleep()


if __name__ == "__main__":
    try:
        RtabmapIglovPlanner().spin()
    except rospy.ROSInterruptException:
        pass
