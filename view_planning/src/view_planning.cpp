/*
 * @file view_planning.cpp
 * @author Zhihao Wang(19B953031@stu.hit.edu.cn), Haoyao Chen(hychen5@hit.edu.cn), Shiwu Zhang, Yunjiang Lou.
 * @date 2023-05-20
 *
 * @copyright Copyright (c) 2023, nROS-Lab, HITsz
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include "ros/ros.h"
#include <ros/console.h>
#include <log4cxx/logger.h>

#include <octomap/octomap.h>
#include <octomap/OcTree.h>
#include <octomap/ColorOcTree.h>

#include <visualization_msgs/Marker.h>
#include <visualization_msgs/MarkerArray.h>
#include <nav_msgs/Odometry.h>

#include <sensor_msgs/Imu.h>
#include <sensor_msgs/PointCloud2.h>  // <<< NEW: required for PointCloud2 subscriber
#include <std_msgs/ColorRGBA.h>
#include <geometry_msgs/Pose.h>
#include <geometry_msgs/Quaternion.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/PointStamped.h>

#include <tf/transform_listener.h>
#include <tf/tf.h>

#include <pcl_ros/transforms.h>
#include <pcl_ros/impl/transforms.hpp>
#include <pcl_ros/point_cloud.h>
#include <pcl/common/transforms.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/conversions.h>
#include <pcl/point_cloud.h>

#include <iostream>
#include <vector>
#include <memory>
#include <math.h>
#include <algorithm>  // std::min/max
#include <cmath>
#include <limits>
#include "dynamic_feature_filter.h"
#include "infomation_cal.h"
#include "igo_planner.h"
#include "esdf_query.h"
#include "safety_layer.h"
using namespace std;
using namespace octomap;

#define USE_IGLOV_PLANNER 1

// ROS publishers
ros::Publisher traject_pub;
ros::Publisher best_view_point_pub;
ros::Publisher candidate_point_pub;
ros::Publisher pub_camera_marker;
ros::Publisher pub_wbad_geometry_markers;
ros::Publisher pub_info_voxel_markers;

Eigen::Vector3d best_view_point;
Eigen::Matrix3d R3_world_robot_init;

typedef octomap::point3d point3d;
typedef pcl::PointCloud<pcl::PointXYZRGB> PointCloud;

octomap::OcTree *cur_tree;
point3d kinect_orig(0, 0, 0);
double max_range = 7; // mapping range

// ---- Frames
std::string camera_frame = "uav1/front_rgbd/color_optical";
std::string camera_link = "uav1/front_rgbd/link";

std::string world_frame = "odom";

// ---- (optional) topics as globals (hardcoded as you asked)
static const std::string kOdomTopic = "/rtabmap/odom";
static const std::string kOdomLastFrameTopic = "/rtabmap/odom_local_map";
static const std::string kImuTopic = "/uav1/mavros/imu/data";
// ===============================
// Safety (ESDF) globals
// ===============================
static std::unique_ptr<safety::VoxbloxEsdfQuery> g_esdf_query;
static safety::Params g_safety_params;
static std::unique_ptr<tf::TransformListener> g_tf_listener;


static view_planner::DynamicFeatureFilter g_dynamic_feature_filter;

struct DynamicOctomapCleanupParams
{
  bool enable_dynamic_octomap_cleanup = true;
  int dynamic_octomap_cleanup_max_nodes_per_cycle = 200;
  int dynamic_octomap_cleanup_free_updates = 1;
  double dynamic_octomap_cleanup_log_throttle_s = 2.0;
  bool dynamic_octomap_cleanup_only_if_occupied = true;
};

static DynamicOctomapCleanupParams g_dynamic_octomap_cleanup_params;

// --- Heading from ODOM (motion direction) ---
static bool g_use_odom_heading = true;      // set via rosparam if you want
static bool g_have_last_odom = false;
static Eigen::Vector3d g_last_odom_pos(0,0,0);
static ros::Time g_last_odom_stamp;

static double g_min_heading_dist = 0.02;  // meters
static double g_min_heading_speed = 0.08; // m/s


// --- NEW: heading low-pass filter (yaw domain) ---
static bool g_have_yaw = false;
static double g_yaw_f = 0.0;

// time constant: bigger => smoother (0.6–1.2s typical)
static double g_tau_heading = 1.0; // seconds


// when moving very slowly, reduce heading updates (prevents jitter)
static double g_speed_ref = 0.4; // m/s


static bool lookupPoseFromTf(const std::string& source_frame,
                             const ros::Time& query_time,
                             Eigen::Matrix4d* T_w_c_out,
                             ros::Time* tf_stamp_out)
{
  if (!T_w_c_out || !g_tf_listener) return false;
  if (source_frame.empty()) return false;

  tf::StampedTransform camera_world_tf;
  try {
    g_tf_listener->lookupTransform(
        world_frame, source_frame, query_time, camera_world_tf);
  } catch (tf::TransformException& ex) {
    return false;
  }

  Eigen::Quaterniond quat(
      camera_world_tf.getRotation().getW(),
      camera_world_tf.getRotation().getX(),
      camera_world_tf.getRotation().getY(),
      camera_world_tf.getRotation().getZ());
  quat.normalize();

  T_w_c_out->setIdentity();
  T_w_c_out->block<3,3>(0,0) = quat.toRotationMatrix();
  T_w_c_out->block<3,1>(0,3) = Eigen::Vector3d(
      camera_world_tf.getOrigin().getX(),
      camera_world_tf.getOrigin().getY(),
      camera_world_tf.getOrigin().getZ());
  if (tf_stamp_out) {
    *tf_stamp_out = camera_world_tf.stamp_;
  }
  return true;
}

static bool lookupCameraPoseFromTf(Eigen::Matrix4d* T_w_c_out)
{
  return lookupPoseFromTf(camera_link, ros::Time(0), T_w_c_out, nullptr);
}

static bool transformCloudToWorldFrame(
    const sensor_msgs::PointCloud2& in_msg, PointCloud* out_cloud)
{
  if (!out_cloud) return false;

  PointCloud cloud_in;
  pcl::fromROSMsg(in_msg, cloud_in);

  if (in_msg.header.frame_id.empty() || in_msg.header.frame_id == world_frame) {
    *out_cloud = cloud_in;
    return true;
  }

  if (!g_tf_listener) return false;

  tf::StampedTransform source_world_tf;
  try {
    g_tf_listener->lookupTransform(
        world_frame,
        in_msg.header.frame_id,
        in_msg.header.stamp.isZero() ? ros::Time(0) : in_msg.header.stamp,
        source_world_tf);
  } catch (tf::TransformException& ex) {
    try {
      g_tf_listener->lookupTransform(
          world_frame, in_msg.header.frame_id, ros::Time(0), source_world_tf);
    } catch (tf::TransformException& ex2) {
      ROS_WARN_STREAM_THROTTLE(
          1.0,
          "[view_planner] Failed to transform odom_last_frame cloud from "
              << in_msg.header.frame_id << " to " << world_frame
              << ": " << ex2.what());
      return false;
    }
  }

  Eigen::Quaternionf q(
      source_world_tf.getRotation().getW(),
      source_world_tf.getRotation().getX(),
      source_world_tf.getRotation().getY(),
      source_world_tf.getRotation().getZ());
  q.normalize();

  Eigen::Matrix4f T = Eigen::Matrix4f::Identity();
  T.block<3, 3>(0, 0) = q.toRotationMatrix();
  T(0, 3) = source_world_tf.getOrigin().getX();
  T(1, 3) = source_world_tf.getOrigin().getY();
  T(2, 3) = source_world_tf.getOrigin().getZ();

  pcl::transformPointCloud(cloud_in, *out_cloud, T);
  out_cloud->header.frame_id = world_frame;
  return true;
}


static void dynamicBBoxesCallback(
    const visualization_msgs::MarkerArray::ConstPtr& msg)
{
  g_dynamic_feature_filter.updateDynamicBoxesFromMarkers(
      *msg, world_frame, g_tf_listener.get());
}

extern std::vector<float> Candidate_AP_score_g;
extern std::vector<float> Candidate_AP_raw_score_g;
extern std::vector<float> Candidate_AP_wbad_g;
extern std::vector<uint8_t> Candidate_AP_active_g;
extern float Anchor_step_size;
extern std::vector<Eigen::Vector3d> WBad_ray_end_pts_g;
extern std::vector<Eigen::Vector3d> WBad_ray_hit_pts_g;
extern std::vector<float> WBad_ray_hit_dist_g;
extern std::vector<float> WBad_ray_gate_g;
extern std::vector<uint8_t> WBad_ray_has_hit_g;

void publishCameraMarker()
{
  double marker_scale = 4;
  Eigen::Vector3d color(0, 1, 0);
  const double sqrt2_2 = sqrt(2) / 2;

  constexpr int n_marker = 8;
  const int marker_id_base = 1 * n_marker;

  visualization_msgs::MarkerArray ma;
  visualization_msgs::Marker marker;

  // <<< CHANGED: use world_frame instead of "/world"
  marker.header.frame_id = world_frame;
  marker.header.stamp = ros::Time::now();
  marker.ns = "camera";
  marker.action = visualization_msgs::Marker::ADD;

  double r_w = 1.0;
  double z_plane = (r_w / 2.0) * marker_scale;
  marker.pose.position.x = z_plane;
  marker.pose.position.y = (r_w / 2.0) * marker_scale;
  marker.pose.position.z = 0;

  marker.type = visualization_msgs::Marker::CUBE;
  marker.scale.x = (r_w / 2.0) * marker_scale;
  marker.scale.y = 0.04 * marker_scale;
  marker.scale.z = 0.04 * marker_scale;
  marker.color.r = color[0];
  marker.color.g = color[1];
  marker.color.b = color[2];
  marker.color.a = 1;

  marker.pose.orientation.x = 0;
  marker.pose.orientation.y = sqrt2_2;
  marker.pose.orientation.z = 0;
  marker.pose.orientation.w = sqrt2_2;
  marker.id = marker_id_base;
  ma.markers.push_back(marker);

  marker.pose.position.y = -(r_w / 2.0) * marker_scale;
  marker.id = marker_id_base + 1;
  ma.markers.push_back(marker);

  marker.scale.x = (r_w)*marker_scale;
  marker.pose.position.x = z_plane;
  marker.pose.position.y = 0;
  marker.pose.position.z = (r_w / 4.0) * marker_scale;
  marker.pose.orientation.x = 0;
  marker.pose.orientation.y = 0;
  marker.pose.orientation.z = sqrt2_2;
  marker.pose.orientation.w = sqrt2_2;
  marker.id = marker_id_base + 2;
  ma.markers.push_back(marker);

  marker.pose.position.z = -(r_w / 4.0) * marker_scale;
  marker.id = marker_id_base + 3;
  ma.markers.push_back(marker);

  marker.scale.x = (3.0 * r_w / 4.0) * marker_scale;
  marker.pose.position.z = (r_w / 8.0) * marker_scale;
  marker.pose.position.x = (r_w / 4.0) * marker_scale;
  marker.pose.position.y = (r_w / 4.0) * marker_scale;
  marker.pose.orientation.x = -0.099;
  marker.pose.orientation.y = -0.239;
  marker.pose.orientation.z = 0.370;
  marker.pose.orientation.w = 0.892;
  marker.id = marker_id_base + 4;
  ma.markers.push_back(marker);

  marker.pose.position.x = (r_w / 4.0) * marker_scale;
  marker.pose.position.y = -(r_w / 4.0) * marker_scale;
  marker.pose.orientation.x = 0.099;
  marker.pose.orientation.y = -0.239;
  marker.pose.orientation.z = -0.370;
  marker.pose.orientation.w = 0.892;
  marker.id = marker_id_base + 5;
  ma.markers.push_back(marker);

  marker.pose.position.z = -(r_w / 8.0) * marker_scale;
  marker.pose.position.x = (r_w / 4.0) * marker_scale;
  marker.pose.position.y = (r_w / 4.0) * marker_scale;
  marker.pose.orientation.x = 0.099;
  marker.pose.orientation.y = 0.239;
  marker.pose.orientation.z = 0.370;
  marker.pose.orientation.w = 0.892;
  marker.id = marker_id_base + 6;
  ma.markers.push_back(marker);

  marker.pose.position.x = (r_w / 4.0) * marker_scale;
  marker.pose.position.y = -(r_w / 4.0) * marker_scale;
  marker.pose.orientation.x = -0.099;
  marker.pose.orientation.y = 0.239;
  marker.pose.orientation.z = -0.370;
  marker.pose.orientation.w = 0.892;
  marker.id = marker_id_base + 7;
  ma.markers.push_back(marker);

  for (visualization_msgs::Marker &m : ma.markers)
  {
    Eigen::Matrix4d T_om;

    Eigen::Vector3d tran_tag_pose(m.pose.position.x, m.pose.position.y, m.pose.position.z);
    Eigen::Quaterniond quat;
    quat.w() = m.pose.orientation.w;
    quat.x() = m.pose.orientation.x;
    quat.y() = m.pose.orientation.y;
    quat.z() = m.pose.orientation.z;

    T_om.block<3, 3>(0, 0) = quat.toRotationMatrix();
    T_om.block<3, 1>(0, 3) = tran_tag_pose;

    Eigen::Matrix4d Twm = g_T_w_c_igo * T_om;

    m.pose.position.x = Twm(0, 3) + g_T_w_c_igo(0, 3);
    m.pose.position.y = Twm(1, 3) + g_T_w_c_igo(1, 3);
    m.pose.position.z = Twm(2, 3) + g_T_w_c_igo(2, 3);

    Eigen::Quaterniond quaternion2(Twm.block<3, 3>(0, 0));
    m.pose.orientation.w = quaternion2.w();
    m.pose.orientation.x = quaternion2.x();
    m.pose.orientation.y = quaternion2.y();
    m.pose.orientation.z = quaternion2.z();
  }

  pub_camera_marker.publish(ma);
}
static inline std_msgs::ColorRGBA mkColor(float r, float g, float b, float a = 1.0f)
{
  std_msgs::ColorRGBA c;
  c.r = r; c.g = g; c.b = b; c.a = a;
  return c;
}

static inline float clamp01(float x)
{
  return std::max(0.0f, std::min(1.0f, x));
}

static inline geometry_msgs::Point toRosPointVis(const Eigen::Vector3d& v)
{
  geometry_msgs::Point p;
  p.x = v.x();
  p.y = v.y();
  p.z = v.z();
  return p;
}

static bool estimateWBadSurfaceNormalAtPointVis(const Eigen::Vector3d& p,
                                                Eigen::Vector3d* normal_out)
{
  if (!normal_out || !g_esdf_query || !g_esdf_query->isReady()) return false;

  auto sample_signed_distance = [](const Eigen::Vector3d& q, float* dist_out) -> bool {
    if (!dist_out || !g_esdf_query) return false;
    return g_esdf_query->querySignedDistance(toRosPointVis(q), dist_out);
  };

  const float eps_values[] = {0.10f, 0.18f, 0.28f};
  for (float eps : eps_values) {
    const Eigen::Vector3d ex(eps, 0.0, 0.0);
    const Eigen::Vector3d ey(0.0, eps, 0.0);
    const Eigen::Vector3d ez(0.0, 0.0, eps);

    float px = 0.0f, mx = 0.0f;
    float py = 0.0f, my = 0.0f;
    float pz = 0.0f, mz = 0.0f;
    if (!sample_signed_distance(p + ex, &px) || !sample_signed_distance(p - ex, &mx) ||
        !sample_signed_distance(p + ey, &py) || !sample_signed_distance(p - ey, &my) ||
        !sample_signed_distance(p + ez, &pz) || !sample_signed_distance(p - ez, &mz)) {
      continue;
    }

    Eigen::Vector3d grad((px - mx) / (2.0f * eps),
                         (py - my) / (2.0f * eps),
                         (pz - mz) / (2.0f * eps));
    const double grad_norm = grad.norm();
    if (grad_norm < 1e-4) continue;

    *normal_out = grad / grad_norm;
    return true;
  }

  return false;
}

static visualization_msgs::Marker makeWBadBaseMarker(const ros::Time& stamp,
                                                     const std::string& ns,
                                                     int id,
                                                     int type)
{
  visualization_msgs::Marker m;
  m.header.frame_id = world_frame;
  m.header.stamp = stamp;
  m.ns = ns;
  m.id = id;
  m.type = type;
  m.action = visualization_msgs::Marker::ADD;
  m.pose.orientation.w = 1.0;
  m.lifetime = ros::Duration(0.0);
  return m;
}

// Score colormap (low -> high): red -> orange -> yellow -> green
static inline std_msgs::ColorRGBA colorFromScore01(float t, float a = 1.0f)
{
  t = clamp01(t);

  float r = 0.0f, g = 0.0f, b = 0.0f;
  if (t < 0.33f) {
    const float u = t / 0.33f;              // 0..1
    r = 1.0f; g = 0.5f * u; b = 0.0f;       // red -> orange
  } else if (t < 0.66f) {
    const float u = (t - 0.33f) / 0.33f;
    r = 1.0f; g = 0.5f + 0.5f * u; b = 0.0f; // orange -> yellow
  } else {
    const float u = (t - 0.66f) / 0.34f;
    r = 1.0f - u; g = 1.0f; b = 0.0f;        // yellow -> green
  }
  return mkColor(r, g, b, a);
}

static inline double densityIndexToWorldCoordVis(int idx)
{
  if (idx > 0) return ((double)idx - 0.5) * Octomap_Resolution_;
  if (idx < 0) return ((double)idx + 0.5) * Octomap_Resolution_;
  return 0.0;
}

static inline Eigen::Vector3d densityNodeToWorldCenterVis(const Node& n)
{
  return Eigen::Vector3d(densityIndexToWorldCoordVis(n.x),
                         densityIndexToWorldCoordVis(n.y),
                         densityIndexToWorldCoordVis(n.z));
}

void Visuallization_Info_Voxels()
{
  static ros::Time last_pub_time(0.0);

  const ros::Time stamp = ros::Time::now();
  if (!last_pub_time.isZero() && (stamp - last_pub_time).toSec() < 0.25) {
    return;
  }
  last_pub_time = stamp;

  visualization_msgs::MarkerArray ma;
  visualization_msgs::Marker clear_all;
  clear_all.action = visualization_msgs::Marker::DELETEALL;
  ma.markers.push_back(clear_all);

  visualization_msgs::Marker density_voxels =
      makeWBadBaseMarker(stamp, "info_density_voxels", 0, visualization_msgs::Marker::CUBE_LIST);
  density_voxels.scale.x = 0.92 * Octomap_Resolution_;
  density_voxels.scale.y = 0.92 * Octomap_Resolution_;
  density_voxels.scale.z = 0.92 * Octomap_Resolution_;
  density_voxels.color = mkColor(1.0f, 0.0f, 0.0f, 0.80f);

  density_voxels.points.reserve(density_map.size());
  for (const auto& kv : density_map) {
    density_voxels.points.push_back(toRosPointVis(densityNodeToWorldCenterVis(kv.first)));
  }

  if (!density_voxels.points.empty()) ma.markers.push_back(density_voxels);

  pub_info_voxel_markers.publish(ma);
}

void Visuallization_WBad_Geometry()
{
  visualization_msgs::MarkerArray ma;

  visualization_msgs::Marker clear_all;
  clear_all.action = visualization_msgs::Marker::DELETEALL;
  ma.markers.push_back(clear_all);

  const ros::Time stamp = ros::Time::now();
  const size_t N = WBad_ray_end_pts_g.size();
  const bool have_ray_debug =
      (WBad_ray_hit_pts_g.size() == N) &&
      (WBad_ray_hit_dist_g.size() == N) &&
      (WBad_ray_gate_g.size() == N) &&
      (WBad_ray_has_hit_g.size() == N);

  const Eigen::Vector3d cam_pos(g_T_w_c_igo(0, 3),
                                g_T_w_c_igo(1, 3),
                                g_T_w_c_igo(2, 3));
  const geometry_msgs::Point cam_p = toRosPointVis(cam_pos);
  const bool recompute_normals = get_wbad_visualization_recompute_normals();

  visualization_msgs::Marker pass_rays =
      makeWBadBaseMarker(stamp, "wbad_pass_rays", 0, visualization_msgs::Marker::LINE_LIST);
  pass_rays.scale.x = 0.018;
  pass_rays.color = mkColor(0.15f, 0.95f, 0.25f, 0.75f);

  visualization_msgs::Marker reject_rays =
      makeWBadBaseMarker(stamp, "wbad_reject_rays", 0, visualization_msgs::Marker::LINE_LIST);
  reject_rays.scale.x = 0.024;
  reject_rays.color = mkColor(1.0f, 0.15f, 0.15f, 0.80f);

  visualization_msgs::Marker fallback_rays =
      makeWBadBaseMarker(stamp, "wbad_fallback_rays", 0, visualization_msgs::Marker::LINE_LIST);
  fallback_rays.scale.x = 0.016;
  fallback_rays.color = mkColor(0.25f, 0.65f, 1.0f, 0.55f);

  if (have_ray_debug) {
    for (size_t i = 0; i < N; ++i) {
      const Eigen::Vector3d& ray_end = WBad_ray_end_pts_g[i];
      const Eigen::Vector3d& hit_point = WBad_ray_hit_pts_g[i];
      const bool have_hit = (WBad_ray_has_hit_g[i] != 0);
      const float wbad = std::isfinite(WBad_ray_gate_g[i]) ? clamp01(WBad_ray_gate_g[i]) : 1.0f;

      if (!have_hit) {
        fallback_rays.points.push_back(cam_p);
        fallback_rays.points.push_back(toRosPointVis(ray_end));
        continue;
      }

      if (!recompute_normals) {
        if (wbad >= 0.5f) {
          pass_rays.points.push_back(cam_p);
          pass_rays.points.push_back(toRosPointVis(hit_point));
        } else {
          reject_rays.points.push_back(cam_p);
          reject_rays.points.push_back(toRosPointVis(hit_point));
        }
        continue;
      }

      Eigen::Vector3d view_from_hit = cam_pos - hit_point;
      const double view_norm = view_from_hit.norm();
      if (view_norm < 1e-4) {
        fallback_rays.points.push_back(cam_p);
        fallback_rays.points.push_back(toRosPointVis(hit_point));
        continue;
      }
      view_from_hit /= view_norm;

      Eigen::Vector3d normal;
      const bool have_normal = estimateWBadSurfaceNormalAtPointVis(hit_point, &normal);
      if (!have_normal) {
        fallback_rays.points.push_back(cam_p);
        fallback_rays.points.push_back(toRosPointVis(hit_point));
      } else if (wbad >= 0.5f) {
        pass_rays.points.push_back(cam_p);
        pass_rays.points.push_back(toRosPointVis(hit_point));
      } else {
        reject_rays.points.push_back(cam_p);
        reject_rays.points.push_back(toRosPointVis(hit_point));
      }
    }
  }

  if (!pass_rays.points.empty()) ma.markers.push_back(pass_rays);
  if (!reject_rays.points.empty()) ma.markers.push_back(reject_rays);
  if (!fallback_rays.points.empty()) ma.markers.push_back(fallback_rays);

  pub_wbad_geometry_markers.publish(ma);
}

void Visuallization_Candidate_Points()
{
  const ros::Time stamp = ros::Time::now();
  const size_t N = Candidate_AP_vec_g.size();
  const bool have_raw_score = (Candidate_AP_raw_score_g.size() == N);
  const bool have_wcam = (Candidate_AP_wcam_g.size() == N);
  const bool have_wbad = (Candidate_AP_wbad_g.size() == N);
  const bool have_active = (Candidate_AP_active_g.size() == N);

  visualization_msgs::Marker clear_all;
  clear_all.header.frame_id = world_frame;
  clear_all.header.stamp = stamp;
  clear_all.action = visualization_msgs::Marker::DELETEALL;
  candidate_point_pub.publish(clear_all);

  if (N == 0) {
    return;
  }

  // Raw score range for heatmap (score=0 -> red).
  float raw_score_max = 0.0f;
  if (have_raw_score) {
    for (size_t i = 0; i < N; ++i) {
      if (have_active && Candidate_AP_active_g[i] == 0) continue;
      const float s = Candidate_AP_raw_score_g[i];
      if (std::isfinite(s) && s > raw_score_max) raw_score_max = s;
    }
  }

  visualization_msgs::Marker points;
  points.header.frame_id = world_frame;
  points.header.stamp = stamp;
  points.ns = "candidate_points";
  points.id = 0;
  points.type = visualization_msgs::Marker::POINTS;
  points.action = visualization_msgs::Marker::ADD;
  points.pose.orientation.w = 1.0;
  points.scale.x = 0.22;
  points.scale.y = 0.22;
  points.color.a = 1.0f;
  points.points.reserve(N);
  points.colors.reserve(N);

  visualization_msgs::Marker wbad_overlay;
  wbad_overlay.header.frame_id = world_frame;
  wbad_overlay.header.stamp = stamp;
  wbad_overlay.ns = "candidate_points_wbad";
  wbad_overlay.id = 0;
  wbad_overlay.type = visualization_msgs::Marker::POINTS;
  wbad_overlay.action = visualization_msgs::Marker::ADD;
  wbad_overlay.pose.orientation.w = 1.0;
  wbad_overlay.scale.x = 0.18;
  wbad_overlay.scale.y = 0.18;
  wbad_overlay.color.a = 1.0f;
  wbad_overlay.points.reserve(N);
  wbad_overlay.colors.reserve(N);

  visualization_msgs::Marker raw_score_overlay;
  raw_score_overlay.header.frame_id = world_frame;
  raw_score_overlay.header.stamp = stamp;
  raw_score_overlay.ns = "candidate_points_raw_score";
  raw_score_overlay.id = 0;
  raw_score_overlay.type = visualization_msgs::Marker::SPHERE_LIST;
  raw_score_overlay.action = visualization_msgs::Marker::ADD;
  raw_score_overlay.pose.orientation.w = 1.0;
  raw_score_overlay.scale.x = 0.15;
  raw_score_overlay.scale.y = 0.15;
  raw_score_overlay.scale.z = 0.15;
  raw_score_overlay.color.a = 1.0f;
  raw_score_overlay.points.reserve(N);
  raw_score_overlay.colors.reserve(N);

  for (size_t i = 0; i < N; ++i)
  {
    if (have_active && Candidate_AP_active_g[i] == 0) continue;

    geometry_msgs::Point p0;
    p0.x = Candidate_AP_vec_g[i].x();
    p0.y = Candidate_AP_vec_g[i].y();
    p0.z = Candidate_AP_vec_g[i].z();

    float raw_score_t = 0.0f;
    if (have_raw_score) {
      const float s = Candidate_AP_raw_score_g[i];
      const float raw_score = (std::isfinite(s) && s > 0.0f) ? s : 0.0f;
      raw_score_t = (raw_score_max > 1e-6f) ? clamp01(raw_score / raw_score_max) : 0.0f;
    }
    const float t = raw_score_t;

    geometry_msgs::Point p = p0;
    p.z += 0.05 + 0.22 * t;  // lift by color metric for clearer separation
    points.points.push_back(p);

    std_msgs::ColorRGBA c;
    if (have_wcam) {
      const float wcam = std::isfinite(Candidate_AP_wcam_g[i]) ? Candidate_AP_wcam_g[i] : -1.0f;
      if (wcam >= 1.5f) {
        c = mkColor(0.10f, 0.95f, 0.20f, 1.0f);       // bonus 1.6 -> green
      } else if (wcam >= 0.95f) {
        c = mkColor(1.0f, 0.95f, 0.10f, 1.0f);        // 1.0 -> yellow
      } else if (wcam >= 0.75f) {
        c = mkColor(1.0f, 0.55f, 0.05f, 1.0f);        // 0.8 -> orange
      } else if (wcam >= 0.45f) {
        c = mkColor(1.0f, 0.45f, 0.45f, 1.0f);        // 0.5 -> light red
      } else {
        c = mkColor(1.0f, 0.10f, 0.10f, 1.0f);        // 0.0 -> red
      }
    } else {
      c = colorFromScore01(t, 1.0f);
    }
    c.a = 1.0f;  // keep candidates opaque
    points.colors.push_back(c);

    if (have_raw_score) {
      geometry_msgs::Point ps = p;
      ps.z += 0.18;
      raw_score_overlay.points.push_back(ps);
      raw_score_overlay.colors.push_back(colorFromScore01(t, 0.95f));
    }

    if (have_wbad) {
      geometry_msgs::Point pw = p;
      pw.z += 0.28;
      wbad_overlay.points.push_back(pw);

      const float wbad = std::isfinite(Candidate_AP_wbad_g[i]) ? clamp01(Candidate_AP_wbad_g[i]) : 0.0f;
      wbad_overlay.colors.push_back(colorFromScore01(wbad, 1.0f));
    }
  }
  candidate_point_pub.publish(points);
  if (have_raw_score) candidate_point_pub.publish(raw_score_overlay);
  if (have_wbad) {
    candidate_point_pub.publish(wbad_overlay);
  }
}

void Visuallization_Trajectors(int index, const vector<Eigen::Vector3d> &anchor_points)
{
  (void)index;
  (void)anchor_points;

  const ros::Time stamp = ros::Time::now();

  // Remove old blue points/lines visualization.
  for (int id = 0; id <= 4; ++id) {
    visualization_msgs::Marker del;
    del.header.frame_id = world_frame;
    del.header.stamp = stamp;
    del.ns = "points_and_lines";
    del.id = id;
    del.action = visualization_msgs::Marker::DELETE;
    traject_pub.publish(del);
  }

  // Optical-axis visualization (+X of camera frame in world).
  visualization_msgs::Marker optical_axis;
  optical_axis.header.frame_id = world_frame;
  optical_axis.header.stamp = stamp;
  optical_axis.ns = "optical_axis_debug";
  optical_axis.id = 0;
  optical_axis.type = visualization_msgs::Marker::ARROW;
  optical_axis.action = visualization_msgs::Marker::ADD;
  optical_axis.pose.orientation.w = 1.0;
  optical_axis.scale.x = 0.06;
  optical_axis.scale.y = 0.12;
  optical_axis.scale.z = 0.12;
  optical_axis.color.a = 1.0;
  optical_axis.color.r = 1.0f;
  optical_axis.color.g = 0.0f;
  optical_axis.color.b = 1.0f;

  Eigen::Vector3d cam_fwd = g_T_w_c_igo.block<3,3>(0,0).col(0);
  const double fn = cam_fwd.norm();
  if (fn > 1e-3) cam_fwd /= fn;
  else           cam_fwd = Eigen::Vector3d(1.0, 0.0, 0.0);

  geometry_msgs::Point p0, p1;
  p0.x = g_T_w_c_igo(0, 3);
  p0.y = g_T_w_c_igo(1, 3);
  p0.z = g_T_w_c_igo(2, 3);
  p1.x = p0.x + 3.0 * cam_fwd.x();
  p1.y = p0.y + 3.0 * cam_fwd.y();
  p1.z = p0.z + 3.0 * cam_fwd.z();
  optical_axis.points.push_back(p0);
  optical_axis.points.push_back(p1);
  traject_pub.publish(optical_axis);

  // Motion-direction visualization (Body_dir_avg in world XY).
  visualization_msgs::Marker motion_axis;
  motion_axis.header.frame_id = world_frame;
  motion_axis.header.stamp = stamp;
  motion_axis.ns = "motion_dir_debug";
  motion_axis.id = 0;
  motion_axis.type = visualization_msgs::Marker::ARROW;
  motion_axis.action = visualization_msgs::Marker::ADD;
  motion_axis.pose.orientation.w = 1.0;
  motion_axis.scale.x = 0.06;
  motion_axis.scale.y = 0.12;
  motion_axis.scale.z = 0.12;
  motion_axis.color.a = 1.0;
  motion_axis.color.r = 0.0f;
  motion_axis.color.g = 1.0f;
  motion_axis.color.b = 1.0f;

  Eigen::Vector3d motion_dir = Body_dir_avg;
  motion_dir.z() = 0.0;
  const double mn = motion_dir.norm();
  if (mn > 1e-3) motion_dir /= mn;
  else           motion_dir = Eigen::Vector3d(1.0, 0.0, 0.0);

  geometry_msgs::Point m0, m1;
  m0 = p0;
  m1.x = m0.x + 3.0 * motion_dir.x();
  m1.y = m0.y + 3.0 * motion_dir.y();
  m1.z = m0.z + 3.0 * motion_dir.z();
  motion_axis.points.push_back(m0);
  motion_axis.points.push_back(m1);
  traject_pub.publish(motion_axis);

  // Delete old labels too, keep only arrows.
  visualization_msgs::Marker del_opt_txt;
  del_opt_txt.header.frame_id = world_frame;
  del_opt_txt.header.stamp = stamp;
  del_opt_txt.ns = "optical_axis_debug";
  del_opt_txt.id = 1;
  del_opt_txt.action = visualization_msgs::Marker::DELETE;
  traject_pub.publish(del_opt_txt);

  visualization_msgs::Marker del_motion_txt;
  del_motion_txt.header.frame_id = world_frame;
  del_motion_txt.header.stamp = stamp;
  del_motion_txt.ns = "motion_dir_debug";
  del_motion_txt.id = 1;
  del_motion_txt.action = visualization_msgs::Marker::DELETE;
  traject_pub.publish(del_motion_txt);
}

const int N = 999;
double random_noise()
{
  return (rand() % (N + 1) / (float)(N + 1)) * 2 - 1;
}

double random_noise(double depth_)
{
  return ((rand() % (N + 1) / (float)(N + 1)) * 2 - 1) * depth_;
}

static void cleanupExpiredDynamicOctomapVoxels()
{
  const std::vector<view_planner::DynamicFeatureFilter::ExpiredDynamicVoxel>
      expired = g_dynamic_feature_filter.takeExpiredDynamicVoxels();
  if (expired.empty()) {
    return;
  }

  const double log_throttle_s =
      std::max(0.1, g_dynamic_octomap_cleanup_params
                        .dynamic_octomap_cleanup_log_throttle_s);
  if (!g_dynamic_octomap_cleanup_params.enable_dynamic_octomap_cleanup ||
      cur_tree == nullptr ||
      Octomap_Resolution_ <= 0.0) {
    ROS_INFO_STREAM_THROTTLE(
        log_throttle_s,
        "[view_planner][dyn_octomap_cleanup] expired_received="
            << expired.size()
            << " cleanup_enabled="
            << g_dynamic_octomap_cleanup_params.enable_dynamic_octomap_cleanup
            << " cur_tree_valid=" << (cur_tree != nullptr)
            << " resolution=" << Octomap_Resolution_
            << " nodes_updated_free=0");
    return;
  }

  const int max_nodes_per_cycle = std::max(
      0,
      g_dynamic_octomap_cleanup_params
          .dynamic_octomap_cleanup_max_nodes_per_cycle);
  const int free_updates = std::max(
      1,
      g_dynamic_octomap_cleanup_params.dynamic_octomap_cleanup_free_updates);

  size_t skipped_no_clear_requested = 0;
  size_t skipped_recovered_static = 0;
  size_t nodes_considered_for_cleanup = 0;
  size_t nodes_missing = 0;
  size_t nodes_skipped_already_free = 0;
  size_t nodes_updated_free = 0;
  size_t nodes_capped = 0;

  const view_planner::DynamicFeatureFilter::Params& filter_params =
      g_dynamic_feature_filter.params();
  const int stable_inliers_required =
      std::max(1, filter_params.dynamic_voxel_stable_inliers_required);

  for (const auto& voxel : expired) {
    if (!voxel.should_clear_octomap) {
      skipped_no_clear_requested++;
      continue;
    }

    const bool recovered_static =
        voxel.stable_inlier_hits >= stable_inliers_required &&
        voxel.final_dynamic_score <=
            filter_params.dynamic_voxel_contaminated_threshold;
    if (recovered_static) {
      skipped_recovered_static++;
      continue;
    }

    if (nodes_considered_for_cleanup >=
        static_cast<size_t>(max_nodes_per_cycle)) {
      nodes_capped++;
      continue;
    }
    nodes_considered_for_cleanup++;

    const Eigen::Vector3d center =
        view_planner::DynamicFeatureFilter::densityNodeToWorldCenter(
            voxel.node,
            Octomap_Resolution_);
    const point3d point(
        static_cast<float>(center.x()),
        static_cast<float>(center.y()),
        static_cast<float>(center.z()));

    octomap::OcTreeNode* node = cur_tree->search(point);
    if (node == nullptr) {
      nodes_missing++;
      continue;
    }

    if (g_dynamic_octomap_cleanup_params
            .dynamic_octomap_cleanup_only_if_occupied &&
        !cur_tree->isNodeOccupied(node)) {
      nodes_skipped_already_free++;
      continue;
    }

    for (int i = 0; i < free_updates; ++i) {
      cur_tree->updateNode(point, false);
    }
    nodes_updated_free++;
  }

  if (nodes_updated_free > 0) {
    cur_tree->updateInnerOccupancy();
  }

  ROS_INFO_STREAM_THROTTLE(
      log_throttle_s,
      "[view_planner][dyn_octomap_cleanup] expired_received="
          << expired.size()
          << " skipped_no_octomap_clear=" << skipped_no_clear_requested
          << " skipped_recovered_static=" << skipped_recovered_static
          << " nodes_updated_free=" << nodes_updated_free
          << " nodes_missing=" << nodes_missing
          << " nodes_skipped_already_free=" << nodes_skipped_already_free
          << " nodes_capped=" << nodes_capped
          << " max_nodes_per_cycle=" << max_nodes_per_cycle
          << " free_updates=" << free_updates);
}

void insertFeatureCloudCallback(const sensor_msgs::PointCloud2::ConstPtr &cloud_msg)
{
  PointCloud cloud;

  {
    if (!transformCloudToWorldFrame(*cloud_msg, &cloud)) {
      return;
    }
  }

  PointCloud filter_input_cloud;
  filter_input_cloud.header = cloud.header;
  filter_input_cloud.header.frame_id = world_frame;
  filter_input_cloud.height = 1;
  filter_input_cloud.is_dense = false;
  filter_input_cloud.points.reserve(cloud.points.size());

  Eigen::Vector4d pwi(0, 0, 0, 1);
  Eigen::Vector4d pci(0, 0, 0, 1);

  {
    for (auto p : cloud.points)
    {
      pwi.x() = p.x;
      pwi.y() = p.y;
      pwi.z() = p.z;

      // keep as-is: original noise injection
      pci = g_T_w_c_igo.inverse() * pwi;
      double depth_ = pci.x();
      pci.x() += random_noise() * 0.001425 * depth_ * depth_;
      pci.y() += random_noise() * 0.01 * depth_;
      pci.z() += random_noise() * 0.01 * depth_;
      pwi = g_T_w_c_igo * pci;

      p.x = pwi.x();
      p.y = pwi.y();
      p.z = pwi.z();

      if (std::abs(p.x) < 0.05 && std::abs(p.y) < 0.05)
        continue;
      if ((std::isnan(p.x) || std::isnan(p.y) || std::isnan(p.z)))
        continue;

      filter_input_cloud.points.push_back(p);
    }
  }
  filter_input_cloud.width = filter_input_cloud.points.size();

  view_planner::DynamicFeatureFilter::FilterResult filter_result;
  {
    Eigen::Matrix4d T_w_visibility = g_T_w_c_igo;
    if (g_dynamic_feature_filter.params().enable_visibility_evidence_gate) {
      const ros::Time tf_time =
          cloud_msg->header.stamp.isZero() ? ros::Time(0)
                                           : cloud_msg->header.stamp;
      if (!lookupPoseFromTf(camera_frame, tf_time, &T_w_visibility, nullptr) &&
          !lookupPoseFromTf(camera_frame, ros::Time(0), &T_w_visibility, nullptr)) {
        ROS_WARN_STREAM_THROTTLE(
            1.0,
            "[view_planner][dyn_filter] visibility evidence gate could not "
            "lookup camera_frame='" << camera_frame
            << "'; falling back to current planner camera pose");
      }
    }
    filter_result = g_dynamic_feature_filter.filterCloud(
        filter_input_cloud,
        T_w_visibility,
        Octomap_Resolution_);
  }

  octomap::Pointcloud hits;
  density_map.clear();

  {
    for (const auto& feature : filter_result.kept_points)
    {
      const pcl::PointXYZRGB& p = feature.point;

      auto search = density_map.find(feature.voxel);
      if (search != density_map.end())
      {
        search->second += 1;
        if (search->second >= 1000)
          search->second = 1000;
      }
      else
      {
        density_map[feature.voxel] = 1;
        hits.push_back(p.x, p.y, p.z);
      }
    }
  }

  {
    cleanupExpiredDynamicOctomapVoxels();
  }

  if (density_map.size() <= 0)
  {
    return;
  }

  kinect_orig.x() = g_T_w_c_igo(0, 3);
  kinect_orig.y() = g_T_w_c_igo(1, 3);
  kinect_orig.z() = g_T_w_c_igo(2, 3);

  {
    cur_tree->insertPointCloud(hits, kinect_orig, max_range);
  }

#if USE_IGLOV_PLANNER
  {
    {
      igo_view_planner(cur_tree);
    }
    {
      best_view_point = run_IGO_ViewPlanner();
    }
  }
#endif

  ros::Time current_time = ros::Time::now();
  geometry_msgs::PointStamped best_viewPoint_stamped;
  best_viewPoint_stamped.header.stamp = current_time;

  best_viewPoint_stamped.header.frame_id = world_frame;

  best_viewPoint_stamped.point.x = best_view_point.x();
  best_viewPoint_stamped.point.y = best_view_point.y();
  best_viewPoint_stamped.point.z = best_view_point.z();

  {
    best_view_point_pub.publish(best_viewPoint_stamped);
  }
}

void odom_callback(const nav_msgs::Odometry::ConstPtr &msg)
{
  const ros::Time stamp = msg->header.stamp.isZero() ? ros::Time::now() : msg->header.stamp;
  geometry_msgs::Pose pose_world = msg->pose.pose;
  if (!msg->header.frame_id.empty() && msg->header.frame_id != world_frame &&
      g_tf_listener) {
    geometry_msgs::PoseStamped pose_in;
    geometry_msgs::PoseStamped pose_out;
    pose_in.header.frame_id = msg->header.frame_id;
    pose_in.header.stamp =
        msg->header.stamp.isZero() ? ros::Time(0) : msg->header.stamp;
    pose_in.pose = msg->pose.pose;
    try {
      g_tf_listener->transformPose(world_frame, pose_in, pose_out);
      pose_world = pose_out.pose;
    } catch (tf::TransformException& ex) {
      ROS_WARN_STREAM_THROTTLE(
          1.0,
          "[view_planner] Failed to transform RTAB-Map odom pose from "
              << msg->header.frame_id << " to " << world_frame
              << ": " << ex.what());
    }
  }

  Eigen::Vector3d translate;
  translate[0] = pose_world.position.x;
  translate[1] = pose_world.position.y;
  translate[2] = pose_world.position.z;

  Eigen::Matrix4d T_w_c = Eigen::Matrix4d::Identity();
  if (lookupCameraPoseFromTf(&T_w_c)) {
    g_T_w_c_igo = T_w_c;
  } else {
    Eigen::Quaterniond quat;
    quat.w() = pose_world.orientation.w;
    quat.x() = pose_world.orientation.x;
    quat.y() = pose_world.orientation.y;
    quat.z() = pose_world.orientation.z;

    g_T_w_c_igo.block<3,3>(0,0) = quat.toRotationMatrix();
    g_T_w_c_igo.block<3,1>(0,3) = translate;
  }
  // --- motion-heading update ---
  if (!g_use_odom_heading) return;

  if (!g_have_last_odom)
  {
    g_last_odom_pos = translate;
    g_last_odom_stamp = stamp;
    g_have_last_odom = true;
    return;
  }

  double dt = (stamp - g_last_odom_stamp).toSec();
  if (dt <= 1e-3 || dt > 1.0)
  {
    g_last_odom_pos = translate;
    g_last_odom_stamp = stamp;
    return;
  }

  Eigen::Vector3d dp = translate - g_last_odom_pos;
  dp.z() = 0.0;

  double dist = dp.head<2>().norm();
  double speed = dist / dt;

  // only update heading if we REALLY moved
  if (dist > g_min_heading_dist && speed > g_min_heading_speed)
  {
    auto wrap_pi = [](double a){
      while (a > M_PI) a -= 2.0 * M_PI;
      while (a < -M_PI) a += 2.0 * M_PI;
      return a;
    };

    // motion yaw from displacement
    double new_yaw = std::atan2(dp.y(), dp.x());

    // --- OPTIONAL: deadband (ignore tiny yaw changes) ---
    static bool have_deadband_yaw = false;
    static double last_yaw_raw = 0.0;
    const double deadband = 3.0 * M_PI / 180.0; // 3 deg

    if (!have_deadband_yaw) {
      last_yaw_raw = new_yaw;
      have_deadband_yaw = true;
    }

    if (std::fabs(wrap_pi(new_yaw - last_yaw_raw)) < deadband) {
      // don't update heading for tiny changes
      g_last_odom_pos = translate;
      g_last_odom_stamp = stamp;
      return;
    }
    last_yaw_raw = new_yaw;

    // --- yaw low-pass ---
    if (!g_have_yaw) {
      g_yaw_f = new_yaw;
      g_have_yaw = true;
    }

    double alpha = dt / (g_tau_heading + dt);
    double s = std::min(1.0, speed / g_speed_ref);
    alpha *= s;

    g_yaw_f = wrap_pi(g_yaw_f + alpha * wrap_pi(new_yaw - g_yaw_f));

    Body_dir_avg = Eigen::Vector3d(std::cos(g_yaw_f), std::sin(g_yaw_f), 0.0);
    Body_dir = Body_dir_avg;
  }

  g_last_odom_pos = translate;
  g_last_odom_stamp = stamp;
}


// body_imu for getting direction of robot base.
static int count_imu = 0;
void body_imu_callback(const sensor_msgs::Imu::ConstPtr &msg)
{

  if (g_use_odom_heading) {
    return;
  }

  Eigen::Quaterniond q2(msg->orientation.w, msg->orientation.x, msg->orientation.y, msg->orientation.z);

  if (count_imu <= 10)
  {
    R3_world_robot_init = q2.matrix();
    count_imu++;
  }
  else
  {
    R3_world_robot_curr = q2.matrix();

    Body_dir = R3_world_robot_init.inverse() * R3_world_robot_curr * Body_dir_init;
    Body_dir.z() = 0;
    Body_dir = Body_dir.normalized();

    Dir_queue.pop_front();
    Dir_queue.push_back(Body_dir);

    Eigen::Vector3d Body_dir_sum(0, 0, 0);
    for (auto it = Dir_queue.begin(); it != Dir_queue.end(); it++)
    {
      Body_dir_sum.x() += (*it).x();
      Body_dir_sum.y() += (*it).y();
      Body_dir_sum.z() += (*it).z();
    }

    Body_dir_avg = Body_dir_sum / 5;
  }
}


template <typename T>
static void loadParamCompat(ros::NodeHandle& pnh,
                            const std::string& canonical_name,
                            const std::string& legacy_name,
                            T& value)
{
  if (pnh.getParam(canonical_name, value)) {
    return;
  }

  if (!legacy_name.empty() && pnh.getParam(legacy_name, value)) {
    ROS_WARN_STREAM_ONCE(
        "[view_planner] Deprecated ROS param '" << legacy_name
            << "' loaded; prefer '" << canonical_name << "'");
  }
}

template <typename T>
static void loadParamCompat(ros::NodeHandle& pnh,
                            const std::string& canonical_name,
                            T& value)
{
  loadParamCompat(pnh, canonical_name, std::string(), value);
}

static void warnClampedParam(const std::string& name,
                             double original,
                             double clamped)
{
  if (std::abs(original - clamped) > 1e-9) {
    ROS_WARN_STREAM(
        "[view_planner] Clamped ROS param '" << name
            << "' from " << original << " to " << clamped);
  }
}

static void warnClampedParam(const std::string& name,
                             int original,
                             int clamped)
{
  if (original != clamped) {
    ROS_WARN_STREAM(
        "[view_planner] Clamped ROS param '" << name
            << "' from " << original << " to " << clamped);
  }
}

static double clampDoubleParam(const std::string& name,
                               double value,
                               double min_value,
                               double max_value)
{
  const double clamped = std::max(min_value, std::min(max_value, value));
  warnClampedParam(name, value, clamped);
  return clamped;
}

static double clampMinDoubleParam(const std::string& name,
                                  double value,
                                  double min_value)
{
  const double clamped = std::max(min_value, value);
  warnClampedParam(name, value, clamped);
  return clamped;
}

static int clampMinIntParam(const std::string& name,
                            int value,
                            int min_value)
{
  const int clamped = std::max(min_value, value);
  warnClampedParam(name, value, clamped);
  return clamped;
}

int Anchor_index_old = 1;

int main(int argc, char **argv)
{
  ros::init(argc, argv, "view_planner");
  ros::NodeHandle n;
  ros::NodeHandle pnh("~");

  pnh.param<std::string>("world_frame", world_frame, world_frame);
  pnh.param<std::string>("camera_frame", camera_frame, camera_frame);
  pnh.param<std::string>("camera_link", camera_link, camera_link);


  std::string dynamic_bboxes_topic = "/onboard_detector/dynamic_bboxes";

  pnh.param<std::string>(
      "dynamic_filter/bboxes_topic",
      dynamic_bboxes_topic,
      dynamic_bboxes_topic);

  bool candidate_wcam_pruning_enabled = true;
  double candidate_wcam_pruning_min_wcam = 0.95;
  pnh.param(
      "candidate_grid/enable_wcam_pruning",
      candidate_wcam_pruning_enabled,
      candidate_wcam_pruning_enabled);
  pnh.param(
      "candidate_grid/min_wcam",
      candidate_wcam_pruning_min_wcam,
      candidate_wcam_pruning_min_wcam);
  set_candidate_wcam_pruning(
      candidate_wcam_pruning_enabled,
      static_cast<float>(candidate_wcam_pruning_min_wcam));
  ROS_INFO_STREAM("[view_planner] candidate grid w_cam pruning: enabled="
                  << candidate_wcam_pruning_enabled
                  << " min_wcam=" << candidate_wcam_pruning_min_wcam);

  WBadOptimizationParams wbad_params;
  pnh.param(
      "planner/wbad_active_sector_enabled",
      wbad_params.active_sector_enabled,
      wbad_params.active_sector_enabled);
  pnh.param(
      "planner/wbad_min_ray_count",
      wbad_params.min_ray_count,
      wbad_params.min_ray_count);
  pnh.param(
      "planner/wbad_max_ray_count",
      wbad_params.max_ray_count,
      wbad_params.max_ray_count);
  pnh.param(
      "planner/wbad_neighbor_bins",
      wbad_params.neighbor_bins,
      wbad_params.neighbor_bins);
  pnh.param(
      "planner/wbad_adaptive_ray_marching",
      wbad_params.adaptive_ray_marching,
      wbad_params.adaptive_ray_marching);

  double wbad_ray_step_min_m = wbad_params.ray_step_min_m;
  double wbad_ray_step_max_m = wbad_params.ray_step_max_m;
  double wbad_clearance_step_scale = wbad_params.clearance_step_scale;
  pnh.param(
      "planner/wbad_ray_step_min_m",
      wbad_ray_step_min_m,
      wbad_ray_step_min_m);
  pnh.param(
      "planner/wbad_ray_step_max_m",
      wbad_ray_step_max_m,
      wbad_ray_step_max_m);
  pnh.param(
      "planner/wbad_clearance_step_scale",
      wbad_clearance_step_scale,
      wbad_clearance_step_scale);
  wbad_params.ray_step_min_m = static_cast<float>(wbad_ray_step_min_m);
  wbad_params.ray_step_max_m = static_cast<float>(wbad_ray_step_max_m);
  wbad_params.clearance_step_scale = static_cast<float>(wbad_clearance_step_scale);

  pnh.param(
      "planner/wbad_surface_gate_cache_enabled",
      wbad_params.surface_gate_cache_enabled,
      wbad_params.surface_gate_cache_enabled);
  pnh.param(
      "planner/wbad_surface_gate_cache_timeout_s",
      wbad_params.surface_gate_cache_timeout_s,
      wbad_params.surface_gate_cache_timeout_s);
  pnh.param(
      "planner/wbad_surface_gate_cache_max_cells",
      wbad_params.surface_gate_cache_max_cells,
      wbad_params.surface_gate_cache_max_cells);
  pnh.param(
      "planner/wbad_visualization_recompute_normals",
      wbad_params.visualization_recompute_normals,
      wbad_params.visualization_recompute_normals);

  set_wbad_optimization_params(wbad_params);
  ROS_INFO_STREAM("[view_planner] WBad optimization params loaded"
                  << " active_sector_enabled=" << wbad_params.active_sector_enabled
                  << " min_ray_count=" << wbad_params.min_ray_count
                  << " max_ray_count=" << wbad_params.max_ray_count
                  << " neighbor_bins=" << wbad_params.neighbor_bins
                  << " adaptive_ray_marching=" << wbad_params.adaptive_ray_marching
                  << " ray_step_min_m=" << wbad_params.ray_step_min_m
                  << " ray_step_max_m=" << wbad_params.ray_step_max_m
                  << " clearance_step_scale=" << wbad_params.clearance_step_scale
                  << " surface_gate_cache_enabled=" << wbad_params.surface_gate_cache_enabled
                  << " surface_gate_cache_timeout_s=" << wbad_params.surface_gate_cache_timeout_s
                  << " surface_gate_cache_max_cells=" << wbad_params.surface_gate_cache_max_cells
                  << " visualization_recompute_normals="
                  << wbad_params.visualization_recompute_normals);

  CandidateOcclusionParams candidate_occlusion_params;
  pnh.param<std::string>(
      "planner/candidate_occlusion_mode",
      candidate_occlusion_params.mode,
      candidate_occlusion_params.mode);
  double wbad_candidate_occlusion_margin_m =
      candidate_occlusion_params.wbad_margin_m;
  pnh.param(
      "planner/wbad_candidate_occlusion_margin_m",
      wbad_candidate_occlusion_margin_m,
      wbad_candidate_occlusion_margin_m);
  candidate_occlusion_params.wbad_margin_m =
      static_cast<float>(wbad_candidate_occlusion_margin_m);
  pnh.param(
      "planner/wbad_candidate_occlusion_use_neighbor_bins",
      candidate_occlusion_params.use_neighbor_bins,
      candidate_occlusion_params.use_neighbor_bins);
  pnh.param(
      "planner/wbad_candidate_occlusion_neighbor_radius_bins",
      candidate_occlusion_params.neighbor_radius_bins,
      candidate_occlusion_params.neighbor_radius_bins);
  pnh.param(
      "debug/compare_wbad_gate_to_exact_occlusion",
      candidate_occlusion_params.compare_wbad_gate_to_exact,
      candidate_occlusion_params.compare_wbad_gate_to_exact);
  set_candidate_occlusion_params(candidate_occlusion_params);
  ROS_INFO_STREAM("[view_planner] candidate occlusion params loaded"
                  << " mode=" << candidate_occlusion_params.mode
                  << " wbad_margin_m="
                  << candidate_occlusion_params.wbad_margin_m
                  << " use_neighbor_bins="
                  << candidate_occlusion_params.use_neighbor_bins
                  << " neighbor_radius_bins="
                  << candidate_occlusion_params.neighbor_radius_bins
                  << " compare_wbad_gate_to_exact="
                  << candidate_occlusion_params.compare_wbad_gate_to_exact);

  DynamicReliabilityScoringParams dynamic_reliability_params;
  loadParamCompat(
      pnh,
      "planner/enable_dynamic_reliability_scoring",
      dynamic_reliability_params.enable_dynamic_reliability_scoring);
  loadParamCompat(
      pnh,
      "planner/dynamic_reliability_radius_voxels",
      dynamic_reliability_params.dynamic_reliability_radius_voxels);
  double dynamic_penalty_gain =
      dynamic_reliability_params.dynamic_penalty_gain;
  double min_dynamic_weight =
      dynamic_reliability_params.min_dynamic_weight;
  double min_static_weight =
      dynamic_reliability_params.min_static_weight;
  double max_static_weight =
      dynamic_reliability_params.max_static_weight;
  double reliability_boundary_red_threshold =
      dynamic_reliability_params.reliability_boundary_red_threshold;
  double reliability_boundary_green_threshold =
      dynamic_reliability_params.reliability_boundary_green_threshold;
  double reliability_boundary_exploration_gain =
      dynamic_reliability_params.reliability_boundary_exploration_gain;
  double reliability_boundary_exploration_cap_ratio =
      dynamic_reliability_params.reliability_boundary_exploration_cap_ratio;
  double reliability_boundary_motion_theta_start_deg =
      dynamic_reliability_params
          .reliability_boundary_motion_theta_start_deg;
  double reliability_boundary_motion_theta_end_deg =
      dynamic_reliability_params.reliability_boundary_motion_theta_end_deg;
  loadParamCompat(
      pnh,
      "planner/dynamic_penalty_gain",
      dynamic_penalty_gain);
  loadParamCompat(
      pnh,
      "planner/min_dynamic_weight",
      min_dynamic_weight);
  loadParamCompat(
      pnh,
      "planner/min_static_weight",
      min_static_weight);
  loadParamCompat(
      pnh,
      "planner/max_static_weight",
      max_static_weight);
  loadParamCompat(
      pnh,
      "planner/enable_dynamic_reliability_boundary_exploration",
      dynamic_reliability_params
          .enable_dynamic_reliability_boundary_exploration);
  loadParamCompat(
      pnh,
      "planner/reliability_boundary_red_threshold",
      reliability_boundary_red_threshold);
  loadParamCompat(
      pnh,
      "planner/reliability_boundary_green_threshold",
      reliability_boundary_green_threshold);
  loadParamCompat(
      pnh,
      "planner/reliability_boundary_radius_cells",
      dynamic_reliability_params.reliability_boundary_radius_cells);
  loadParamCompat(
      pnh,
      "planner/reliability_boundary_exploration_gain",
      reliability_boundary_exploration_gain);
  loadParamCompat(
      pnh,
      "planner/reliability_boundary_exploration_cap_ratio",
      reliability_boundary_exploration_cap_ratio);
  loadParamCompat(
      pnh,
      "planner/reliability_boundary_motion_theta_start_deg",
      reliability_boundary_motion_theta_start_deg);
  loadParamCompat(
      pnh,
      "planner/reliability_boundary_motion_theta_end_deg",
      reliability_boundary_motion_theta_end_deg);

  dynamic_reliability_params.dynamic_reliability_radius_voxels =
      clampMinIntParam(
          "planner/dynamic_reliability_radius_voxels",
          dynamic_reliability_params.dynamic_reliability_radius_voxels,
          0);
  dynamic_penalty_gain =
      clampMinDoubleParam(
          "planner/dynamic_penalty_gain", dynamic_penalty_gain, 0.0);
  min_dynamic_weight =
      clampDoubleParam(
          "planner/min_dynamic_weight", min_dynamic_weight, 0.0, 1.0);
  min_static_weight =
      clampDoubleParam(
          "planner/min_static_weight", min_static_weight, 0.0, 1.0);
  if (max_static_weight < min_static_weight) {
    warnClampedParam(
        "planner/max_static_weight", max_static_weight, min_static_weight);
    max_static_weight = min_static_weight;
  }
  reliability_boundary_red_threshold =
      clampDoubleParam(
          "planner/reliability_boundary_red_threshold",
          reliability_boundary_red_threshold,
          0.0,
          1.0);
  reliability_boundary_green_threshold =
      clampDoubleParam(
          "planner/reliability_boundary_green_threshold",
          reliability_boundary_green_threshold,
          0.0,
          1.0);
  if (reliability_boundary_green_threshold <
      reliability_boundary_red_threshold) {
    warnClampedParam(
        "planner/reliability_boundary_green_threshold",
        reliability_boundary_green_threshold,
        reliability_boundary_red_threshold);
    reliability_boundary_green_threshold =
        reliability_boundary_red_threshold;
  }
  dynamic_reliability_params.reliability_boundary_radius_cells =
      clampMinIntParam(
          "planner/reliability_boundary_radius_cells",
          dynamic_reliability_params.reliability_boundary_radius_cells,
          0);
  reliability_boundary_exploration_gain =
      clampMinDoubleParam(
          "planner/reliability_boundary_exploration_gain",
          reliability_boundary_exploration_gain,
          0.0);
  reliability_boundary_exploration_cap_ratio =
      clampMinDoubleParam(
          "planner/reliability_boundary_exploration_cap_ratio",
          reliability_boundary_exploration_cap_ratio,
          0.0);
  reliability_boundary_motion_theta_start_deg =
      clampDoubleParam(
          "planner/reliability_boundary_motion_theta_start_deg",
          reliability_boundary_motion_theta_start_deg,
          0.0,
          180.0);
  reliability_boundary_motion_theta_end_deg =
      clampDoubleParam(
          "planner/reliability_boundary_motion_theta_end_deg",
          reliability_boundary_motion_theta_end_deg,
          0.0,
          180.0);
  if (reliability_boundary_motion_theta_end_deg <
      reliability_boundary_motion_theta_start_deg) {
    warnClampedParam(
        "planner/reliability_boundary_motion_theta_end_deg",
        reliability_boundary_motion_theta_end_deg,
        reliability_boundary_motion_theta_start_deg);
    reliability_boundary_motion_theta_end_deg =
        reliability_boundary_motion_theta_start_deg;
  }

  dynamic_reliability_params.dynamic_penalty_gain =
      static_cast<float>(dynamic_penalty_gain);
  dynamic_reliability_params.min_dynamic_weight =
      static_cast<float>(min_dynamic_weight);
  dynamic_reliability_params.min_static_weight =
      static_cast<float>(min_static_weight);
  dynamic_reliability_params.max_static_weight =
      static_cast<float>(max_static_weight);
  dynamic_reliability_params.reliability_boundary_red_threshold =
      static_cast<float>(reliability_boundary_red_threshold);
  dynamic_reliability_params.reliability_boundary_green_threshold =
      static_cast<float>(reliability_boundary_green_threshold);
  dynamic_reliability_params.reliability_boundary_exploration_gain =
      static_cast<float>(reliability_boundary_exploration_gain);
  dynamic_reliability_params.reliability_boundary_exploration_cap_ratio =
      static_cast<float>(reliability_boundary_exploration_cap_ratio);
  dynamic_reliability_params.reliability_boundary_motion_theta_start_deg =
      static_cast<float>(reliability_boundary_motion_theta_start_deg);
  dynamic_reliability_params.reliability_boundary_motion_theta_end_deg =
      static_cast<float>(reliability_boundary_motion_theta_end_deg);
  set_dynamic_reliability_scoring_params(dynamic_reliability_params);

  DynamicEscapeScoringParams dynamic_escape_params;
  loadParamCompat(
      pnh,
      "planner/enable_dynamic_escape_scoring",
      dynamic_escape_params.enable_dynamic_escape_scoring);
  double dynamic_escape_activation_threat =
      dynamic_escape_params.activation_threat;
  double dynamic_escape_release_threat =
      dynamic_escape_params.release_threat;
  double dynamic_escape_hold_time_s =
      dynamic_escape_params.hold_time_s;
  double dynamic_escape_max_object_distance_m =
      dynamic_escape_params.max_object_distance_m;
  double dynamic_escape_front_angle_deg =
      dynamic_escape_params.front_angle_deg;
  double dynamic_escape_prediction_time_s =
      dynamic_escape_params.prediction_time_s;
  double dynamic_escape_gain =
      dynamic_escape_params.escape_gain;
  double dynamic_escape_reveal_gain =
      dynamic_escape_params.reveal_gain;
  double dynamic_escape_info_gain_weight =
      dynamic_escape_params.info_gain_weight;
  double dynamic_escape_boundary_weight =
      dynamic_escape_params.boundary_weight;
  double dynamic_escape_lateral_gamma =
      dynamic_escape_params.lateral_gamma;
  double dynamic_escape_projected_clearance_margin_deg =
      dynamic_escape_params.projected_clearance_margin_deg;
  double dynamic_escape_wcam_min =
      dynamic_escape_params.escape_wcam_min;
  double dynamic_escape_min_relax =
      dynamic_escape_params.min_relax;
  double dynamic_escape_min_evidence_gate =
      dynamic_escape_params.min_evidence_gate;
  double dynamic_escape_min_size_gate =
      dynamic_escape_params.min_size_gate;
  double dynamic_escape_side_commit_time_s =
      dynamic_escape_params.side_commit_time_s;
  double dynamic_escape_side_switch_ratio =
      dynamic_escape_params.side_switch_ratio;
  double dynamic_escape_wrong_side_penalty =
      dynamic_escape_params.wrong_side_penalty;

  loadParamCompat(
      pnh,
      "planner/dynamic_escape_activation_threat",
      dynamic_escape_activation_threat);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_release_threat",
      dynamic_escape_release_threat);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_hold_time_s",
      dynamic_escape_hold_time_s);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_max_object_distance_m",
      dynamic_escape_max_object_distance_m);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_front_angle_deg",
      dynamic_escape_front_angle_deg);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_prediction_time_s",
      dynamic_escape_prediction_time_s);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_gain",
      dynamic_escape_gain);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_reveal_gain",
      dynamic_escape_reveal_gain);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_info_gain_weight",
      dynamic_escape_info_gain_weight);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_boundary_weight",
      dynamic_escape_boundary_weight);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_lateral_gamma",
      dynamic_escape_lateral_gamma);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_projected_clearance_margin_deg",
      dynamic_escape_projected_clearance_margin_deg);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_wcam_min",
      dynamic_escape_wcam_min);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_min_relax",
      dynamic_escape_min_relax);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_min_evidence_gate",
      dynamic_escape_min_evidence_gate);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_min_size_gate",
      dynamic_escape_min_size_gate);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_relax_look_penalty",
      dynamic_escape_params.relax_look_penalty);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_relax_direction_penalty",
      dynamic_escape_params.relax_direction_penalty);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_enable_object_centric_candidates",
      dynamic_escape_params.enable_object_centric_candidates);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_side_commit_time_s",
      dynamic_escape_side_commit_time_s);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_side_switch_ratio",
      dynamic_escape_side_switch_ratio);
  loadParamCompat(
      pnh,
      "planner/dynamic_escape_wrong_side_penalty",
      dynamic_escape_wrong_side_penalty);

  auto loadFloatVectorParam =
      [&](const std::string& name, std::vector<float>* target) {
        if (!target) return;
        std::vector<double> values;
        if (!pnh.getParam(name, values)) {
          return;
        }
        std::vector<float> converted;
        for (double v : values) {
          if (std::isfinite(v)) {
            converted.push_back(static_cast<float>(v));
          }
        }
        if (!converted.empty()) {
          *target = converted;
        }
      };
  loadFloatVectorParam(
      "planner/dynamic_escape_lateral_offsets",
      &dynamic_escape_params.lateral_offsets);
  loadFloatVectorParam(
      "planner/dynamic_escape_forward_offsets",
      &dynamic_escape_params.forward_offsets);

  dynamic_escape_activation_threat =
      clampDoubleParam(
          "planner/dynamic_escape_activation_threat",
          dynamic_escape_activation_threat,
          0.0,
          1.0);
  dynamic_escape_release_threat =
      clampDoubleParam(
          "planner/dynamic_escape_release_threat",
          dynamic_escape_release_threat,
          0.0,
          1.0);
  if (dynamic_escape_release_threat > dynamic_escape_activation_threat) {
    warnClampedParam(
        "planner/dynamic_escape_release_threat",
        dynamic_escape_release_threat,
        dynamic_escape_activation_threat);
    dynamic_escape_release_threat = dynamic_escape_activation_threat;
  }
  dynamic_escape_hold_time_s =
      clampMinDoubleParam(
          "planner/dynamic_escape_hold_time_s",
          dynamic_escape_hold_time_s,
          0.0);
  dynamic_escape_max_object_distance_m =
      clampMinDoubleParam(
          "planner/dynamic_escape_max_object_distance_m",
          dynamic_escape_max_object_distance_m,
          0.1);
  dynamic_escape_front_angle_deg =
      clampDoubleParam(
          "planner/dynamic_escape_front_angle_deg",
          dynamic_escape_front_angle_deg,
          1.0,
          179.0);
  dynamic_escape_prediction_time_s =
      clampMinDoubleParam(
          "planner/dynamic_escape_prediction_time_s",
          dynamic_escape_prediction_time_s,
          0.0);
  dynamic_escape_gain =
      clampMinDoubleParam(
          "planner/dynamic_escape_gain",
          dynamic_escape_gain,
          0.0);
  dynamic_escape_reveal_gain =
      clampMinDoubleParam(
          "planner/dynamic_escape_reveal_gain",
          dynamic_escape_reveal_gain,
          0.0);
  dynamic_escape_info_gain_weight =
      clampMinDoubleParam(
          "planner/dynamic_escape_info_gain_weight",
          dynamic_escape_info_gain_weight,
          0.0);
  dynamic_escape_boundary_weight =
      clampMinDoubleParam(
          "planner/dynamic_escape_boundary_weight",
          dynamic_escape_boundary_weight,
          0.0);
  dynamic_escape_lateral_gamma =
      clampMinDoubleParam(
          "planner/dynamic_escape_lateral_gamma",
          dynamic_escape_lateral_gamma,
          0.1);
  dynamic_escape_projected_clearance_margin_deg =
      clampMinDoubleParam(
          "planner/dynamic_escape_projected_clearance_margin_deg",
          dynamic_escape_projected_clearance_margin_deg,
          0.0);
  dynamic_escape_wcam_min =
      clampDoubleParam(
          "planner/dynamic_escape_wcam_min",
          dynamic_escape_wcam_min,
          0.0,
          2.0);
  dynamic_escape_min_relax =
      clampDoubleParam(
          "planner/dynamic_escape_min_relax",
          dynamic_escape_min_relax,
          0.0,
          1.0);
  dynamic_escape_min_evidence_gate =
      clampDoubleParam(
          "planner/dynamic_escape_min_evidence_gate",
          dynamic_escape_min_evidence_gate,
          0.0,
          1.0);
  dynamic_escape_min_size_gate =
      clampDoubleParam(
          "planner/dynamic_escape_min_size_gate",
          dynamic_escape_min_size_gate,
          0.0,
          1.0);
  dynamic_escape_side_commit_time_s =
      clampMinDoubleParam(
          "planner/dynamic_escape_side_commit_time_s",
          dynamic_escape_side_commit_time_s,
          0.0);
  dynamic_escape_side_switch_ratio =
      clampMinDoubleParam(
          "planner/dynamic_escape_side_switch_ratio",
          dynamic_escape_side_switch_ratio,
          1.0);
  dynamic_escape_wrong_side_penalty =
      clampDoubleParam(
          "planner/dynamic_escape_wrong_side_penalty",
          dynamic_escape_wrong_side_penalty,
          0.0,
          1.0);

  dynamic_escape_params.activation_threat =
      static_cast<float>(dynamic_escape_activation_threat);
  dynamic_escape_params.release_threat =
      static_cast<float>(dynamic_escape_release_threat);
  dynamic_escape_params.hold_time_s =
      static_cast<float>(dynamic_escape_hold_time_s);
  dynamic_escape_params.max_object_distance_m =
      static_cast<float>(dynamic_escape_max_object_distance_m);
  dynamic_escape_params.front_angle_deg =
      static_cast<float>(dynamic_escape_front_angle_deg);
  dynamic_escape_params.prediction_time_s =
      static_cast<float>(dynamic_escape_prediction_time_s);
  dynamic_escape_params.escape_gain =
      static_cast<float>(dynamic_escape_gain);
  dynamic_escape_params.reveal_gain =
      static_cast<float>(dynamic_escape_reveal_gain);
  dynamic_escape_params.info_gain_weight =
      static_cast<float>(dynamic_escape_info_gain_weight);
  dynamic_escape_params.boundary_weight =
      static_cast<float>(dynamic_escape_boundary_weight);
  dynamic_escape_params.lateral_gamma =
      static_cast<float>(dynamic_escape_lateral_gamma);
  dynamic_escape_params.projected_clearance_margin_deg =
      static_cast<float>(dynamic_escape_projected_clearance_margin_deg);
  dynamic_escape_params.escape_wcam_min =
      static_cast<float>(dynamic_escape_wcam_min);
  dynamic_escape_params.min_relax =
      static_cast<float>(dynamic_escape_min_relax);
  dynamic_escape_params.min_evidence_gate =
      static_cast<float>(dynamic_escape_min_evidence_gate);
  dynamic_escape_params.min_size_gate =
      static_cast<float>(dynamic_escape_min_size_gate);
  dynamic_escape_params.side_commit_time_s =
      static_cast<float>(dynamic_escape_side_commit_time_s);
  dynamic_escape_params.side_switch_ratio =
      static_cast<float>(dynamic_escape_side_switch_ratio);
  dynamic_escape_params.wrong_side_penalty =
      static_cast<float>(dynamic_escape_wrong_side_penalty);
  set_dynamic_escape_scoring_params(dynamic_escape_params);
  ROS_INFO_STREAM(
      "[view_planner] dynamic visual escape params:"
          << " enabled="
          << dynamic_escape_params.enable_dynamic_escape_scoring
          << " activation_threat="
          << dynamic_escape_params.activation_threat
          << " release_threat="
          << dynamic_escape_params.release_threat
          << " hold_time_s="
          << dynamic_escape_params.hold_time_s
          << " max_object_distance_m="
          << dynamic_escape_params.max_object_distance_m
          << " front_angle_deg="
          << dynamic_escape_params.front_angle_deg
          << " prediction_time_s="
          << dynamic_escape_params.prediction_time_s
          << " escape_gain="
          << dynamic_escape_params.escape_gain
          << " reveal_gain="
          << dynamic_escape_params.reveal_gain
          << " info_gain_weight="
          << dynamic_escape_params.info_gain_weight
          << " boundary_weight="
          << dynamic_escape_params.boundary_weight
          << " lateral_gamma="
          << dynamic_escape_params.lateral_gamma
          << " projected_clearance_margin_deg="
          << dynamic_escape_params.projected_clearance_margin_deg
          << " escape_wcam_min="
          << dynamic_escape_params.escape_wcam_min
          << " min_relax="
          << dynamic_escape_params.min_relax
          << " min_evidence_gate="
          << dynamic_escape_params.min_evidence_gate
          << " min_size_gate="
          << dynamic_escape_params.min_size_gate
          << " relax_look="
          << dynamic_escape_params.relax_look_penalty
          << " relax_direction="
          << dynamic_escape_params.relax_direction_penalty
          << " object_centric_candidates="
          << dynamic_escape_params.enable_object_centric_candidates
          << " lateral_offsets="
          << dynamic_escape_params.lateral_offsets.size()
          << " forward_offsets="
          << dynamic_escape_params.forward_offsets.size()
          << " side_commit_time_s="
          << dynamic_escape_params.side_commit_time_s
          << " side_switch_ratio="
          << dynamic_escape_params.side_switch_ratio
          << " wrong_side_penalty="
          << dynamic_escape_params.wrong_side_penalty);

  view_planner::DynamicFeatureFilter::Params dynamic_filter_params;
  pnh.param(
      "dynamic_filter/enable",
      dynamic_filter_params.enable_filter,
      dynamic_filter_params.enable_filter);
  pnh.param(
      "dynamic_filter/padding_m",
      dynamic_filter_params.dynamic_box_padding_m,
      dynamic_filter_params.dynamic_box_padding_m);
  pnh.param(
      "dynamic_filter/timeout_s",
      dynamic_filter_params.dynamic_box_timeout_s,
      dynamic_filter_params.dynamic_box_timeout_s);
  pnh.param(
      "dynamic_filter/enable_voxel_memory_filter",
      dynamic_filter_params.enable_dynamic_voxel_memory_filter,
      dynamic_filter_params.enable_dynamic_voxel_memory_filter);
  pnh.param(
      "dynamic_filter/voxel_mark_score",
      dynamic_filter_params.dynamic_voxel_mark_score,
      dynamic_filter_params.dynamic_voxel_mark_score);
  pnh.param(
      "dynamic_filter/voxel_inside_feature_score",
      dynamic_filter_params.dynamic_voxel_inside_feature_score,
      dynamic_filter_params.dynamic_voxel_inside_feature_score);
  pnh.param(
      "dynamic_filter/voxel_outlier_score",
      dynamic_filter_params.dynamic_voxel_outlier_score,
      dynamic_filter_params.dynamic_voxel_outlier_score);
  pnh.param(
      "dynamic_filter/voxel_unknown_score",
      dynamic_filter_params.dynamic_voxel_unknown_score,
      dynamic_filter_params.dynamic_voxel_unknown_score);
  pnh.param(
      "dynamic_filter/voxel_inlier_clear_score",
      dynamic_filter_params.dynamic_voxel_inlier_clear_score,
      dynamic_filter_params.dynamic_voxel_inlier_clear_score);
  pnh.param(
      "dynamic_filter/voxel_contaminated_threshold",
      dynamic_filter_params.dynamic_voxel_contaminated_threshold,
      dynamic_filter_params.dynamic_voxel_contaminated_threshold);
  pnh.param(
      "dynamic_filter/voxel_clear_threshold",
      dynamic_filter_params.dynamic_voxel_clear_threshold,
      dynamic_filter_params.dynamic_voxel_clear_threshold);
  pnh.param(
      "dynamic_filter/voxel_stable_inliers_required",
      dynamic_filter_params.dynamic_voxel_stable_inliers_required,
      dynamic_filter_params.dynamic_voxel_stable_inliers_required);
  pnh.param(
      "dynamic_filter/voxel_max_cells",
      dynamic_filter_params.dynamic_voxel_max_cells,
      dynamic_filter_params.dynamic_voxel_max_cells);
  pnh.param(
      "dynamic_filter/remove_suspicious_inliers",
      dynamic_filter_params.remove_suspicious_inliers,
      dynamic_filter_params.remove_suspicious_inliers);
  pnh.param(
      "dynamic_filter/enable_occlusion_filter",
      dynamic_filter_params.enable_dynamic_occlusion_filter,
      dynamic_filter_params.enable_dynamic_occlusion_filter);
  pnh.param(
      "dynamic_filter/occlusion_remove_inliers",
      dynamic_filter_params.dynamic_occlusion_remove_inliers,
      dynamic_filter_params.dynamic_occlusion_remove_inliers);
  pnh.param(
      "dynamic_filter/occlusion_padding_m",
      dynamic_filter_params.dynamic_occlusion_padding_m,
      dynamic_filter_params.dynamic_occlusion_padding_m);
  pnh.param(
      "dynamic_filter/occlusion_min_behind_m",
      dynamic_filter_params.dynamic_occlusion_min_behind_m,
      dynamic_filter_params.dynamic_occlusion_min_behind_m);
  pnh.param(
      "dynamic_filter/box_mark_max_voxels_per_box",
      dynamic_filter_params.dynamic_box_mark_max_voxels_per_box,
      dynamic_filter_params.dynamic_box_mark_max_voxels_per_box);
  pnh.param(
      "dynamic_filter/feature_quality_min_points_per_voxel",
      dynamic_filter_params.feature_quality_min_points_per_voxel,
      dynamic_filter_params.feature_quality_min_points_per_voxel);
  loadParamCompat(
      pnh,
      "dynamic_filter/enable_visibility_evidence_gate",
      dynamic_filter_params.enable_visibility_evidence_gate);
  loadParamCompat(
      pnh,
      "dynamic_filter/treat_out_of_view_outliers_as_neutral",
      dynamic_filter_params.treat_out_of_view_outliers_as_neutral);
  loadParamCompat(
      pnh,
      "dynamic_filter/enable_static_recovery_score",
      dynamic_filter_params.enable_static_recovery_score);

  double visibility_horizontal_fov_deg =
      dynamic_filter_params.visibility_horizontal_fov_deg;
  double visibility_vertical_fov_deg =
      dynamic_filter_params.visibility_vertical_fov_deg;
  double visibility_min_depth =
      dynamic_filter_params.visibility_min_depth;
  double visibility_max_depth =
      dynamic_filter_params.visibility_max_depth;
  double dynamic_voxel_static_score_gain =
      dynamic_filter_params.dynamic_voxel_static_score_gain;
  double dynamic_voxel_static_score_max =
      dynamic_filter_params.dynamic_voxel_static_score_max;
  double dynamic_voxel_static_score_decay_on_bad_evidence =
      dynamic_filter_params.dynamic_voxel_static_score_decay_on_bad_evidence;
  double dynamic_voxel_risk_epsilon =
      dynamic_filter_params.dynamic_voxel_risk_epsilon;
  double dynamic_voxel_outlier_confidence_weight =
      dynamic_filter_params.dynamic_voxel_outlier_confidence_weight;
  double dynamic_voxel_unknown_confidence_weight =
      dynamic_filter_params.dynamic_voxel_unknown_confidence_weight;
  loadParamCompat(
      pnh,
      "dynamic_filter/visibility_horizontal_fov_deg",
      visibility_horizontal_fov_deg);
  loadParamCompat(
      pnh,
      "dynamic_filter/visibility_vertical_fov_deg",
      visibility_vertical_fov_deg);
  loadParamCompat(
      pnh,
      "dynamic_filter/visibility_min_depth",
      visibility_min_depth);
  loadParamCompat(
      pnh,
      "dynamic_filter/visibility_max_depth",
      visibility_max_depth);
  loadParamCompat(
      pnh,
      "dynamic_filter/dynamic_voxel_static_score_gain",
      "dynamic_filter/voxel_static_score_gain",
      dynamic_voxel_static_score_gain);
  loadParamCompat(
      pnh,
      "dynamic_filter/dynamic_voxel_static_score_max",
      "dynamic_filter/voxel_static_score_max",
      dynamic_voxel_static_score_max);
  loadParamCompat(
      pnh,
      "dynamic_filter/dynamic_voxel_static_score_decay_on_bad_evidence",
      "dynamic_filter/voxel_static_score_decay_on_bad_evidence",
      dynamic_voxel_static_score_decay_on_bad_evidence);
  loadParamCompat(
      pnh,
      "dynamic_filter/dynamic_voxel_risk_epsilon",
      "dynamic_filter/voxel_risk_epsilon",
      dynamic_voxel_risk_epsilon);
  loadParamCompat(
      pnh,
      "dynamic_filter/dynamic_voxel_outlier_confidence_weight",
      "dynamic_filter/voxel_outlier_confidence_weight",
      dynamic_voxel_outlier_confidence_weight);
  loadParamCompat(
      pnh,
      "dynamic_filter/dynamic_voxel_unknown_confidence_weight",
      "dynamic_filter/voxel_unknown_confidence_weight",
      dynamic_voxel_unknown_confidence_weight);
  loadParamCompat(
      pnh,
      "dynamic_filter/enable_dynamic_voxel_time_decay",
      "dynamic_filter/enable_voxel_time_decay",
      dynamic_filter_params.enable_dynamic_voxel_time_decay);
  loadParamCompat(
      pnh,
      "dynamic_filter/dynamic_voxel_decay_tau_s",
      "dynamic_filter/voxel_decay_tau_s",
      dynamic_filter_params.dynamic_voxel_decay_tau_s);
  loadParamCompat(
      pnh,
      "dynamic_filter/dynamic_voxel_short_pass_ttl_s",
      "dynamic_filter/voxel_short_pass_ttl_s",
      dynamic_filter_params.dynamic_voxel_short_pass_ttl_s);
  loadParamCompat(
      pnh,
      "dynamic_filter/dynamic_voxel_long_ttl_s",
      "dynamic_filter/voxel_long_ttl_s",
      dynamic_filter_params.dynamic_voxel_long_ttl_s);
  loadParamCompat(
      pnh,
      "dynamic_filter/dynamic_voxel_bad_evidence_hold_s",
      "dynamic_filter/voxel_bad_evidence_hold_s",
      dynamic_filter_params.dynamic_voxel_bad_evidence_hold_s);
  loadParamCompat(
      pnh,
      "dynamic_filter/dynamic_voxel_short_pass_max_marks",
      "dynamic_filter/voxel_short_pass_max_marks",
      dynamic_filter_params.dynamic_voxel_short_pass_max_marks);
  loadParamCompat(
      pnh,
      "dynamic_filter/dynamic_voxel_short_pass_max_outliers",
      "dynamic_filter/voxel_short_pass_max_outliers",
      dynamic_filter_params.dynamic_voxel_short_pass_max_outliers);
  loadParamCompat(
      pnh,
      "dynamic_filter/dynamic_voxel_short_pass_max_unknowns",
      "dynamic_filter/voxel_short_pass_max_unknowns",
      dynamic_filter_params.dynamic_voxel_short_pass_max_unknowns);

  dynamic_filter_params.dynamic_voxel_stable_inliers_required =
      std::max(1, dynamic_filter_params.dynamic_voxel_stable_inliers_required);
  dynamic_filter_params.dynamic_voxel_max_cells =
      std::max(1, dynamic_filter_params.dynamic_voxel_max_cells);
  dynamic_filter_params.dynamic_box_mark_max_voxels_per_box =
      std::max(1, dynamic_filter_params.dynamic_box_mark_max_voxels_per_box);
  dynamic_filter_params.feature_quality_min_points_per_voxel =
      std::max(1, dynamic_filter_params.feature_quality_min_points_per_voxel);
  dynamic_filter_params.visibility_horizontal_fov_deg =
      clampDoubleParam(
          "dynamic_filter/visibility_horizontal_fov_deg",
          visibility_horizontal_fov_deg,
          1.0,
          179.0);
  dynamic_filter_params.visibility_vertical_fov_deg =
      clampDoubleParam(
          "dynamic_filter/visibility_vertical_fov_deg",
          visibility_vertical_fov_deg,
          1.0,
          179.0);
  dynamic_filter_params.visibility_min_depth =
      clampMinDoubleParam(
          "dynamic_filter/visibility_min_depth",
          visibility_min_depth,
          0.0);
  visibility_max_depth =
      clampMinDoubleParam(
          "dynamic_filter/visibility_max_depth",
          visibility_max_depth,
          dynamic_filter_params.visibility_min_depth);
  dynamic_filter_params.visibility_max_depth = visibility_max_depth;
  dynamic_filter_params.dynamic_voxel_static_score_gain =
      static_cast<float>(
          clampMinDoubleParam(
              "dynamic_filter/dynamic_voxel_static_score_gain",
              dynamic_voxel_static_score_gain,
              0.0));
  dynamic_filter_params.dynamic_voxel_static_score_max =
      static_cast<float>(
          clampMinDoubleParam(
              "dynamic_filter/dynamic_voxel_static_score_max",
              dynamic_voxel_static_score_max,
              0.0));
  dynamic_filter_params.dynamic_voxel_static_score_decay_on_bad_evidence =
      static_cast<float>(
          clampDoubleParam(
              "dynamic_filter/dynamic_voxel_static_score_decay_on_bad_evidence",
              dynamic_voxel_static_score_decay_on_bad_evidence,
              0.0,
              1.0));
  dynamic_filter_params.dynamic_voxel_risk_epsilon =
      static_cast<float>(
          clampMinDoubleParam(
              "dynamic_filter/dynamic_voxel_risk_epsilon",
              dynamic_voxel_risk_epsilon,
              static_cast<double>(std::numeric_limits<float>::epsilon())));
  dynamic_filter_params.dynamic_voxel_outlier_confidence_weight =
      static_cast<float>(
          clampMinDoubleParam(
              "dynamic_filter/dynamic_voxel_outlier_confidence_weight",
              dynamic_voxel_outlier_confidence_weight,
              0.0));
  dynamic_filter_params.dynamic_voxel_unknown_confidence_weight =
      static_cast<float>(
          clampMinDoubleParam(
              "dynamic_filter/dynamic_voxel_unknown_confidence_weight",
              dynamic_voxel_unknown_confidence_weight,
              0.0));
  dynamic_filter_params.dynamic_voxel_decay_tau_s =
      clampMinDoubleParam(
          "dynamic_filter/dynamic_voxel_decay_tau_s",
          dynamic_filter_params.dynamic_voxel_decay_tau_s,
          0.100001);
  dynamic_filter_params.dynamic_voxel_short_pass_ttl_s =
      clampMinDoubleParam(
          "dynamic_filter/dynamic_voxel_short_pass_ttl_s",
          dynamic_filter_params.dynamic_voxel_short_pass_ttl_s,
          0.0);
  dynamic_filter_params.dynamic_voxel_long_ttl_s =
      clampMinDoubleParam(
          "dynamic_filter/dynamic_voxel_long_ttl_s",
          dynamic_filter_params.dynamic_voxel_long_ttl_s,
          0.0);
  dynamic_filter_params.dynamic_voxel_bad_evidence_hold_s =
      clampMinDoubleParam(
          "dynamic_filter/dynamic_voxel_bad_evidence_hold_s",
          dynamic_filter_params.dynamic_voxel_bad_evidence_hold_s,
          0.0);
  dynamic_filter_params.dynamic_voxel_short_pass_max_marks =
      clampMinIntParam(
          "dynamic_filter/dynamic_voxel_short_pass_max_marks",
          dynamic_filter_params.dynamic_voxel_short_pass_max_marks,
          0);
  dynamic_filter_params.dynamic_voxel_short_pass_max_outliers =
      clampMinIntParam(
          "dynamic_filter/dynamic_voxel_short_pass_max_outliers",
          dynamic_filter_params.dynamic_voxel_short_pass_max_outliers,
          0);
  dynamic_filter_params.dynamic_voxel_short_pass_max_unknowns =
      clampMinIntParam(
          "dynamic_filter/dynamic_voxel_short_pass_max_unknowns",
          dynamic_filter_params.dynamic_voxel_short_pass_max_unknowns,
          0);
  g_dynamic_feature_filter.setParams(dynamic_filter_params);
  setDynamicFeatureFilter(&g_dynamic_feature_filter);

  loadParamCompat(
      pnh,
      "dynamic_filter/enable_dynamic_octomap_cleanup",
      "enable_dynamic_octomap_cleanup",
      g_dynamic_octomap_cleanup_params.enable_dynamic_octomap_cleanup);
  loadParamCompat(
      pnh,
      "dynamic_filter/dynamic_octomap_cleanup_max_nodes_per_cycle",
      "dynamic_octomap_cleanup_max_nodes_per_cycle",
      g_dynamic_octomap_cleanup_params
          .dynamic_octomap_cleanup_max_nodes_per_cycle);
  loadParamCompat(
      pnh,
      "dynamic_filter/dynamic_octomap_cleanup_free_updates",
      "dynamic_octomap_cleanup_free_updates",
      g_dynamic_octomap_cleanup_params.dynamic_octomap_cleanup_free_updates);
  loadParamCompat(
      pnh,
      "dynamic_filter/dynamic_octomap_cleanup_log_throttle_s",
      "dynamic_octomap_cleanup_log_throttle_s",
      g_dynamic_octomap_cleanup_params
          .dynamic_octomap_cleanup_log_throttle_s);
  loadParamCompat(
      pnh,
      "dynamic_filter/dynamic_octomap_cleanup_only_if_occupied",
      "dynamic_octomap_cleanup_only_if_occupied",
      g_dynamic_octomap_cleanup_params
          .dynamic_octomap_cleanup_only_if_occupied);
  g_dynamic_octomap_cleanup_params
      .dynamic_octomap_cleanup_max_nodes_per_cycle =
      clampMinIntParam(
          "dynamic_filter/dynamic_octomap_cleanup_max_nodes_per_cycle",
          g_dynamic_octomap_cleanup_params
              .dynamic_octomap_cleanup_max_nodes_per_cycle,
          0);
  g_dynamic_octomap_cleanup_params.dynamic_octomap_cleanup_free_updates =
      clampMinIntParam(
          "dynamic_filter/dynamic_octomap_cleanup_free_updates",
          g_dynamic_octomap_cleanup_params
              .dynamic_octomap_cleanup_free_updates,
          1);
  g_dynamic_octomap_cleanup_params
      .dynamic_octomap_cleanup_log_throttle_s =
      clampMinDoubleParam(
          "dynamic_filter/dynamic_octomap_cleanup_log_throttle_s",
          g_dynamic_octomap_cleanup_params
              .dynamic_octomap_cleanup_log_throttle_s,
          0.1);

  ROS_INFO_STREAM(
      "[view_planner] dynamic extensions params:"
          << " static_recovery="
          << dynamic_filter_params.enable_static_recovery_score
          << " static_gain="
          << dynamic_filter_params.dynamic_voxel_static_score_gain
          << " static_max="
          << dynamic_filter_params.dynamic_voxel_static_score_max
          << " static_bad_decay="
          << dynamic_filter_params.dynamic_voxel_static_score_decay_on_bad_evidence
          << " visibility_gate="
          << dynamic_filter_params.enable_visibility_evidence_gate
          << " visibility_fov_deg="
          << dynamic_filter_params.visibility_horizontal_fov_deg
          << "x"
          << dynamic_filter_params.visibility_vertical_fov_deg
          << " visibility_depth_m=["
          << dynamic_filter_params.visibility_min_depth
          << ","
          << dynamic_filter_params.visibility_max_depth
          << "] treat_oov_outliers_neutral="
          << dynamic_filter_params.treat_out_of_view_outliers_as_neutral
          << " decay="
          << dynamic_filter_params.enable_dynamic_voxel_time_decay
          << " tau_s="
          << dynamic_filter_params.dynamic_voxel_decay_tau_s
          << " short_ttl_s="
          << dynamic_filter_params.dynamic_voxel_short_pass_ttl_s
          << " long_ttl_s="
          << dynamic_filter_params.dynamic_voxel_long_ttl_s
          << " bad_hold_s="
          << dynamic_filter_params.dynamic_voxel_bad_evidence_hold_s
          << " reliability_scoring="
          << dynamic_reliability_params.enable_dynamic_reliability_scoring
          << " reliability_radius_voxels="
          << dynamic_reliability_params.dynamic_reliability_radius_voxels
          << " dynamic_penalty_gain="
          << dynamic_reliability_params.dynamic_penalty_gain
          << " min_dynamic_weight="
          << dynamic_reliability_params.min_dynamic_weight
          << " min_static_weight="
          << dynamic_reliability_params.min_static_weight
          << " max_static_weight="
          << dynamic_reliability_params.max_static_weight
          << " reliability_boundary_exploration="
          << dynamic_reliability_params
                 .enable_dynamic_reliability_boundary_exploration
          << " boundary_red="
          << dynamic_reliability_params.reliability_boundary_red_threshold
          << " boundary_green="
          << dynamic_reliability_params.reliability_boundary_green_threshold
          << " boundary_radius_cells="
          << dynamic_reliability_params.reliability_boundary_radius_cells
          << " boundary_gain="
          << dynamic_reliability_params
                 .reliability_boundary_exploration_gain
          << " boundary_cap_ratio="
          << dynamic_reliability_params
                 .reliability_boundary_exploration_cap_ratio
          << " boundary_motion_theta_deg=["
          << dynamic_reliability_params
                 .reliability_boundary_motion_theta_start_deg
          << ","
          << dynamic_reliability_params
                 .reliability_boundary_motion_theta_end_deg
          << "]"
          << " octomap_cleanup="
          << g_dynamic_octomap_cleanup_params.enable_dynamic_octomap_cleanup
          << " cleanup_max_nodes="
          << g_dynamic_octomap_cleanup_params
                 .dynamic_octomap_cleanup_max_nodes_per_cycle
          << " cleanup_free_updates="
          << g_dynamic_octomap_cleanup_params
                 .dynamic_octomap_cleanup_free_updates
          << " cleanup_only_if_occupied="
          << g_dynamic_octomap_cleanup_params
                 .dynamic_octomap_cleanup_only_if_occupied);

  g_tf_listener = std::make_unique<tf::TransformListener>(ros::Duration(10.0));

  double info_voxel_visualization_rate_hz = 2.0;
  pnh.param("visualization/info_voxel_publish_rate_hz", info_voxel_visualization_rate_hz, info_voxel_visualization_rate_hz);

  // ===============================
  // Safety params (tunable)
  // ===============================
  pnh.param("safety/clearance_threshold_m", g_safety_params.clearance_threshold_m, 1.5f);

  pnh.param("safety/unknown_bonus_factor",  g_safety_params.unknown_bonus_factor,  1.15f);

  // --- NEW: Occlusion gate (ray check) params ---
  pnh.param("safety/ray_step_m",          g_safety_params.ray_step_m,          0.10f);
  pnh.param("safety/ray_hit_clearance_m", g_safety_params.ray_hit_clearance_m, 0.05f);
  pnh.param("safety/ray_unknown_as_hit",  g_safety_params.ray_unknown_as_hit,  false);

  pnh.param("safety/occupied_min_range_m", g_safety_params.occupied_min_range_m, 2.0f);
  pnh.param("safety/ray_end_margin_m",     g_safety_params.ray_end_margin_m,     0.35f);


  // ===============================
  // ESDF Query init (subscribe ESDF layer)
  // ===============================
  safety::VoxbloxEsdfQuery::Config esdf_cfg;
  pnh.param<std::string>(
      "safety/esdf_layer_topic", esdf_cfg.esdf_layer_topic,
      std::string("/esdf_server/esdf_map_out"));
  pnh.param("safety/esdf_interpolate", esdf_cfg.interpolate, true);

  // distance <= 0 means collision/inside obstacle in typical ESDF
  double occ_dist = 0.0;
  pnh.param("safety/occupied_distance_m", occ_dist, 0.0);
  esdf_cfg.occupied_distance_m = occ_dist;

  // optional clamp
  double max_q = 6.0;
  pnh.param("safety/max_query_distance_m", max_q, 6.0);
  esdf_cfg.max_query_distance_m = max_q;

  ROS_INFO_STREAM("[view_planner] world_frame=" << world_frame
                  << ", camera_frame=" << camera_frame
                  << ", esdf_layer_topic=" << esdf_cfg.esdf_layer_topic);

  g_esdf_query = std::make_unique<safety::VoxbloxEsdfQuery>(n, esdf_cfg);

  ros::Subscriber odom_sub = n.subscribe<nav_msgs::Odometry>(kOdomTopic, 1, odom_callback);
  ros::Subscriber sub_view_robot_camera = n.subscribe<sensor_msgs::Imu>(kImuTopic, 1, body_imu_callback);
  ros::Subscriber sub_rtabmap_last_frame = n.subscribe<sensor_msgs::PointCloud2>(kOdomLastFrameTopic, 1, &insertFeatureCloudCallback);
  ros::Subscriber dynamic_bboxes_sub = n.subscribe<visualization_msgs::MarkerArray>(dynamic_bboxes_topic, 1, dynamicBBoxesCallback);

  // PUBLISHER
  best_view_point_pub = n.advertise<geometry_msgs::PointStamped>("best_view_point", 10, true);

  // PUBLISHER for VISUALIZATION
  // Keep a generous queue because candidate marker bursts can still be dense.
  candidate_point_pub = n.advertise<visualization_msgs::Marker>("visualization_candidate_points", 3000);
  pub_wbad_geometry_markers =
      n.advertise<visualization_msgs::MarkerArray>("visualization_wbad_geometry", 10);
  pub_info_voxel_markers =
      n.advertise<visualization_msgs::MarkerArray>("visualization_info_voxels", 10);
  traject_pub = n.advertise<visualization_msgs::Marker>("visualization_traject", 10);
  pub_camera_marker = n.advertise<visualization_msgs::MarkerArray>("camera_marker", 10);


  octomap::OcTree new_tree(Octomap_Resolution_);
  cur_tree = &new_tree;

  Init_Anchor_points();
  Init_Sample_points();

  set_esdf_query_backend(g_esdf_query.get());
set_safety_params(g_safety_params);


  Rot_90 << -0.0, -1.0, 0.0,
      1.0, -0.0, 0.0,
      0.0, 0.0, 1.0;

  ros::Rate loop_rate(50);
  ros::Time last_info_voxel_visualization_pub(0.0);

  while (ros::ok())
  {
    const ros::Time visualization_now = ros::Time::now();

    const double info_voxel_period =
        info_voxel_visualization_rate_hz > 1e-6 ? 1.0 / info_voxel_visualization_rate_hz : 0.0;
    if (info_voxel_visualization_rate_hz > 1e-6 &&
        (last_info_voxel_visualization_pub.isZero() ||
         (visualization_now - last_info_voxel_visualization_pub).toSec() >= info_voxel_period)) {
      last_info_voxel_visualization_pub = visualization_now;
      {
        Visuallization_Info_Voxels();
      }
    }

    if (Anchor_index > Anchor_index_old)
    {
      Anchor_index_old = Anchor_index;

      Visuallization_Trajectors(Anchor_index - 1, Anchor_points);
      {
        Visuallization_Candidate_Points();
      }
      {
        Visuallization_WBad_Geometry();
      }
      {
        publishCameraMarker();
      }
    }


    if (g_esdf_query && !g_esdf_query->isReady()) {
      ROS_WARN_THROTTLE(
          1.0,
          "[view_planner] ESDF not ready yet "
          "(no /esdf_server/esdf_map_out received?)");
    }


    {
      ros::spinOnce();
    }
    {
      loop_rate.sleep();
    }
  }

  return 0;
}
