#include "dynamic_feature_filter.h"

#include <geometry_msgs/PoseStamped.h>
#include <pcl_conversions/pcl_conversions.h>
#include <std_msgs/Header.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

namespace view_planner
{

namespace
{

Eigen::Matrix4d poseMsgToMatrix(const geometry_msgs::Pose& pose)
{
  Eigen::Quaterniond q(
      pose.orientation.w,
      pose.orientation.x,
      pose.orientation.y,
      pose.orientation.z);

  if (q.norm() < 1e-6) {
    q = Eigen::Quaterniond::Identity();
  } else {
    q.normalize();
  }

  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  T.block<3, 3>(0, 0) = q.toRotationMatrix();
  T.block<3, 1>(0, 3) = Eigen::Vector3d(
      pose.position.x,
      pose.position.y,
      pose.position.z);

  return T;
}

bool transformMarkerPoseToWorld(
    const visualization_msgs::Marker& marker,
    const std::string& world_frame,
    tf::TransformListener* tf_listener,
    geometry_msgs::PoseStamped* pose_world_out)
{
  if (!pose_world_out) {
    return false;
  }

  geometry_msgs::PoseStamped pose_in;
  pose_in.header = marker.header;
  pose_in.pose = marker.pose;

  if (pose_in.header.frame_id.empty()) {
    pose_in.header.frame_id = world_frame;
  }

  try {
    if (pose_in.header.frame_id != world_frame && tf_listener) {
      tf_listener->transformPose(world_frame, pose_in, *pose_world_out);
    } else {
      *pose_world_out = pose_in;
    }
    return true;
  } catch (tf::TransformException& ex) {
    try {
      pose_in.header.stamp = ros::Time(0);

      if (pose_in.header.frame_id != world_frame && tf_listener) {
        tf_listener->transformPose(world_frame, pose_in, *pose_world_out);
      } else {
        *pose_world_out = pose_in;
      }
      return true;
    } catch (tf::TransformException& ex2) {
      ROS_WARN_STREAM_THROTTLE(
          1.0,
          "[view_planner] Failed to transform dynamic bbox marker from "
              << pose_in.header.frame_id << " to " << world_frame
              << ": " << ex2.what());
      return false;
    }
  }
}

static bool isRtabmapCurrentInlier(const pcl::PointXYZRGB& p)
{
  return p.g >= 180 && p.r <= 80 && p.b <= 80;
}

static bool isRtabmapOutlier(const pcl::PointXYZRGB& p)
{
  return p.r >= 180 && p.g >= 180 && p.b <= 80;
}

bool isPointInsideDynamicBox(
    const Eigen::Vector3d& p_w,
    const DynamicBox& box,
    double padding)
{
  Eigen::Vector3d p_box;
  if (box.oriented) {
    p_box = box.R_w_box.transpose() * (p_w - box.center_w);
  } else {
    p_box = p_w - box.center_w;
  }

  const Eigen::Vector3d half_extents =
      0.5 * box.size + Eigen::Vector3d::Constant(padding);
  return std::abs(p_box.x()) <= half_extents.x() &&
         std::abs(p_box.y()) <= half_extents.y() &&
         std::abs(p_box.z()) <= half_extents.z();
}

bool isPointInsideDynamicBoxes(
    const Eigen::Vector3d& p_w,
    const std::vector<DynamicBox>& boxes,
    double padding)
{
  for (const auto& box : boxes) {
    if (isPointInsideDynamicBox(p_w, box, padding)) {
      return true;
    }
  }
  return false;
}

float clampFloat(float value, float min_value, float max_value)
{
  return std::max(min_value, std::min(max_value, value));
}

double degToRad(double deg)
{
  return deg * M_PI / 180.0;
}

float normalizedEpsilon(const DynamicFeatureFilter::Params& params)
{
  return std::max(
      params.dynamic_voxel_risk_epsilon,
      std::numeric_limits<float>::epsilon());
}

float computeVoxelDynamicRisk(
    const DynamicVoxelState& state,
    const DynamicFeatureFilter::Params& params)
{
  // Dynamic risk: R_v = D_v / (D_v + S_v + eps).
  const float dynamic_score = std::max(0.0f, state.dynamic_score);
  const float static_score = std::max(0.0f, state.static_score);
  const float denom =
      dynamic_score + static_score + normalizedEpsilon(params);
  return clampFloat(dynamic_score / denom, 0.0f, 1.0f);
}

float computeVoxelStaticConfidence(
    const DynamicVoxelState& state,
    const DynamicFeatureFilter::Params& params)
{
  // Static confidence:
  // C_v = S_v / (S_v + D_v + w_out O_v + w_unknown U_v + eps).
  const float dynamic_score = std::max(0.0f, state.dynamic_score);
  const float static_score = std::max(0.0f, state.static_score);
  const float outlier_weight =
      std::max(0.0f, params.dynamic_voxel_outlier_confidence_weight);
  const float unknown_weight =
      std::max(0.0f, params.dynamic_voxel_unknown_confidence_weight);
  const float weighted_bad_evidence =
      outlier_weight * static_cast<float>(std::max(0, state.outlier_hits)) +
      unknown_weight * static_cast<float>(std::max(0, state.unknown_hits));
  const float denom =
      static_score + dynamic_score + weighted_bad_evidence +
      normalizedEpsilon(params);
  return clampFloat(static_score / denom, 0.0f, 1.0f);
}

void decayStaticScoreOnBadEvidence(
    DynamicVoxelState& state,
    const DynamicFeatureFilter::Params& params,
    const ros::Time& now)
{
  if (!params.enable_static_recovery_score) {
    return;
  }

  const float max_static_score =
      std::max(0.0f, params.dynamic_voxel_static_score_max);
  const float decay =
      clampFloat(
          params.dynamic_voxel_static_score_decay_on_bad_evidence,
          0.0f,
          1.0f);
  state.static_score =
      clampFloat(state.static_score * decay, 0.0f, max_static_score);
  state.last_decay_update = now;
}

ros::Time normalizedTimeOrNow(const ros::Time& stamp)
{
  return stamp.isZero() ? ros::Time::now() : stamp;
}

ros::Time cloudStampOrNow(const pcl::PCLHeader& header)
{
  if (header.stamp == 0) {
    return ros::Time::now();
  }

  const std_msgs::Header ros_header = pcl_conversions::fromPCL(header);
  return normalizedTimeOrNow(ros_header.stamp);
}

double secondsSinceOrInfinity(
    const ros::Time& now,
    const ros::Time& stamp)
{
  if (stamp.isZero()) {
    return std::numeric_limits<double>::infinity();
  }

  const double dt = (now - stamp).toSec();
  if (!std::isfinite(dt)) {
    return std::numeric_limits<double>::infinity();
  }
  return std::max(0.0, dt);
}

bool isStampRecent(
    const ros::Time& now,
    const ros::Time& stamp,
    double hold_s)
{
  return hold_s > 0.0 &&
         !stamp.isZero() &&
         secondsSinceOrInfinity(now, stamp) <= hold_s;
}

bool applyDynamicScoreDecayToState(
    DynamicVoxelState& state,
    const DynamicFeatureFilter::Params& params,
    const ros::Time& now)
{
  if (!params.enable_dynamic_voxel_time_decay) {
    if (state.last_decay_update.isZero()) {
      state.last_decay_update = now;
    }
    return false;
  }

  ros::Time reference = state.last_decay_update;
  if (reference.isZero()) {
    reference =
        state.last_dynamic_seen.isZero() ? now : state.last_dynamic_seen;
  }

  const double dt = (now - reference).toSec();
  state.last_decay_update = now;
  if (!std::isfinite(dt) || dt <= 1e-6) {
    return false;
  }

  // Time decay: D_v(t) = D_v(t0) * exp(-dt / tau).
  const double tau = std::max(0.100001, params.dynamic_voxel_decay_tau_s);
  const float decay = static_cast<float>(std::exp(-dt / tau));
  state.dynamic_score = std::max(0.0f, state.dynamic_score * decay);
  return true;
}

bool isShortDynamicPass(
    const DynamicVoxelState& state,
    const DynamicFeatureFilter::Params& params)
{
  return state.dynamic_marks <=
             std::max(0, params.dynamic_voxel_short_pass_max_marks) &&
         state.outlier_hits <=
             std::max(0, params.dynamic_voxel_short_pass_max_outliers) &&
         state.unknown_hits <=
             std::max(0, params.dynamic_voxel_short_pass_max_unknowns);
}

bool hasRecoveredAsStatic(
    const DynamicVoxelState& state,
    const DynamicFeatureFilter::Params& params)
{
  return state.stable_inlier_hits >=
             std::max(1, params.dynamic_voxel_stable_inliers_required) &&
         state.dynamic_score <= params.dynamic_voxel_contaminated_threshold;
}

bool hasStrongRecentStableInliers(
    const DynamicVoxelState& state,
    const DynamicFeatureFilter::Params& params,
    const ros::Time& now)
{
  const int strong_hits =
      std::max(1, (std::max(1, params.dynamic_voxel_stable_inliers_required) + 1) / 2);
  return isStampRecent(
             now,
             state.last_inlier_seen,
             params.dynamic_voxel_bad_evidence_hold_s) &&
         (state.stable_inlier_hits >= strong_hits ||
          state.static_score > state.dynamic_score);
}

bool shouldRequestOctomapClearForExpiredVoxel(
    const DynamicVoxelState& state,
    const DynamicFeatureFilter::Params& params,
    const ros::Time& now)
{
  const bool short_pass = isShortDynamicPass(state, params);
  const bool recovered_static = hasRecoveredAsStatic(state, params);
  const bool weak_static_evidence =
      state.static_score <= state.dynamic_score ||
      state.stable_inlier_hits <
          std::max(1, params.dynamic_voxel_stable_inliers_required);

  return short_pass &&
         !recovered_static &&
         weak_static_evidence &&
         !hasStrongRecentStableInliers(state, params, now);
}

DynamicFeatureFilter::ExpiredDynamicVoxel makeExpiredDynamicVoxel(
    const Node& node,
    const DynamicVoxelState& state,
    const DynamicFeatureFilter::Params& params,
    const ros::Time& now)
{
  DynamicFeatureFilter::ExpiredDynamicVoxel expired;
  expired.node = node;
  expired.should_clear_octomap =
      shouldRequestOctomapClearForExpiredVoxel(state, params, now);
  expired.expired_at = now;
  expired.final_dynamic_score = state.dynamic_score;
  expired.final_static_score = state.static_score;
  expired.dynamic_marks = state.dynamic_marks;
  expired.stable_inlier_hits = state.stable_inlier_hits;
  return expired;
}

}  // namespace

DynamicFeatureFilter::DynamicFeatureFilter() = default;

void DynamicFeatureFilter::setParams(const Params& params)
{
  params_ = params;
}

DynamicFeatureFilter::Params& DynamicFeatureFilter::params()
{
  return params_;
}

const DynamicFeatureFilter::Params& DynamicFeatureFilter::params() const
{
  return params_;
}

bool DynamicFeatureFilter::updateDynamicBoxesFromMarkers(
    const visualization_msgs::MarkerArray& msg,
    const std::string& world_frame,
    tf::TransformListener* tf_listener)
{
  const ros::Time now = ros::Time::now();
  std::vector<DynamicBox> boxes_tmp;
  bool saw_delete_all = false;

  for (const auto& marker : msg.markers)
  {
    if (marker.action == visualization_msgs::Marker::DELETEALL) {
      saw_delete_all = true;
      continue;
    }

    if (marker.action == visualization_msgs::Marker::DELETE) {
      continue;
    }

    geometry_msgs::PoseStamped pose_world;
    if (!transformMarkerPoseToWorld(
            marker, world_frame, tf_listener, &pose_world))
    {
      continue;
    }

    const Eigen::Matrix4d T_w_marker = poseMsgToMatrix(pose_world.pose);

    if (marker.type == visualization_msgs::Marker::CUBE &&
        marker.scale.x > 0.0 &&
        marker.scale.y > 0.0 &&
        marker.scale.z > 0.0)
    {
      DynamicBox box;
      box.center_w = Eigen::Vector3d(
          pose_world.pose.position.x,
          pose_world.pose.position.y,
          pose_world.pose.position.z);
      box.size = Eigen::Vector3d(
          marker.scale.x,
          marker.scale.y,
          marker.scale.z);
      box.R_w_box = T_w_marker.block<3, 3>(0, 0);
      box.stamp = now;
      box.id = marker.id;
      box.oriented = true;

      boxes_tmp.push_back(box);
      continue;
    }

    if (!marker.points.empty())
    {
      bool first = true;
      Eigen::Vector3d p_min = Eigen::Vector3d::Zero();
      Eigen::Vector3d p_max = Eigen::Vector3d::Zero();

      for (const auto& gp : marker.points)
      {
        const Eigen::Vector4d p_local(gp.x, gp.y, gp.z, 1.0);
        const Eigen::Vector3d p_w = (T_w_marker * p_local).head<3>();

        if (first) {
          p_min = p_w;
          p_max = p_w;
          first = false;
        } else {
          p_min = p_min.cwiseMin(p_w);
          p_max = p_max.cwiseMax(p_w);
        }
      }

      const Eigen::Vector3d size = p_max - p_min;
      if (size.x() <= 1e-4 || size.y() <= 1e-4 || size.z() <= 1e-4) {
        continue;
      }

      DynamicBox box;
      box.center_w = 0.5 * (p_min + p_max);
      box.size = size;
      box.R_w_box = Eigen::Matrix3d::Identity();
      box.stamp = now;
      box.id = marker.id;
      box.oriented = false;

      boxes_tmp.push_back(box);
      continue;
    }

  }

  {
    std::lock_guard<std::mutex> lock(dynamic_boxes_mutex_);
    if (saw_delete_all) {
      dynamic_boxes_.clear();
    }
    if (!boxes_tmp.empty()) {
      dynamic_boxes_ = boxes_tmp;
    }
  }

  if (!boxes_tmp.empty()) {
    for (const auto& box : boxes_tmp) {
      markDynamicBoxVoxels(box, Octomap_Resolution_);
    }
  }

  return true;
}

std::vector<DynamicBox> DynamicFeatureFilter::getActiveDynamicBoxesSnapshot()
    const
{
  std::vector<DynamicBox> boxes;
  const ros::Time now = ros::Time::now();

  std::lock_guard<std::mutex> lock(dynamic_boxes_mutex_);
  for (const auto& box : dynamic_boxes_)
  {
    if (!box.stamp.isZero()) {
      const double age = (now - box.stamp).toSec();
      if (age > params_.dynamic_box_timeout_s) {
        continue;
      }
    }
    boxes.push_back(box);
  }

  return boxes;
}

bool DynamicFeatureFilter::segmentIntersectsDynamicBoxBeforePoint(
    const Eigen::Vector3d& camera_w,
    const Eigen::Vector3d& point_w,
    const DynamicBox& box) const
{
  const Eigen::Vector3d d_w = point_w - camera_w;
  const double segment_length = d_w.norm();
  if (segment_length < 1e-6) {
    return false;
  }

  Eigen::Vector3d origin_box;
  Eigen::Vector3d direction_box;
  if (box.oriented) {
    origin_box = box.R_w_box.transpose() * (camera_w - box.center_w);
    direction_box = box.R_w_box.transpose() * d_w;
  } else {
    origin_box = camera_w - box.center_w;
    direction_box = d_w;
  }

  const Eigen::Vector3d half_extents =
      0.5 * box.size +
      Eigen::Vector3d::Constant(params_.dynamic_occlusion_padding_m);
  double t_min = 0.0;
  double t_max = 1.0;

  for (int axis = 0; axis < 3; ++axis) {
    const double min_v = -half_extents(axis);
    const double max_v = half_extents(axis);
    const double origin = origin_box(axis);
    const double dir = direction_box(axis);

    if (std::abs(dir) < 1e-9) {
      if (origin < min_v || origin > max_v) {
        return false;
      }
      continue;
    }

    double t1 = (min_v - origin) / dir;
    double t2 = (max_v - origin) / dir;
    if (t1 > t2) {
      std::swap(t1, t2);
    }

    t_min = std::max(t_min, t1);
    t_max = std::min(t_max, t2);
    if (t_min > t_max) {
      return false;
    }
  }

  const double t_hit = std::max(0.0, t_min);
  const double hit_distance = t_hit * segment_length;
  return hit_distance <
         segment_length - params_.dynamic_occlusion_min_behind_m;
}

bool DynamicFeatureFilter::rayToPointIntersectsDynamicBoxes(
    const Eigen::Vector3d& camera_w,
    const Eigen::Vector3d& point_w,
    const std::vector<DynamicBox>& boxes) const
{
  for (const auto& box : boxes) {
    if (segmentIntersectsDynamicBoxBeforePoint(camera_w, point_w, box)) {
      return true;
    }
  }
  return false;
}

DynamicFeatureFilter::VisibilityClass
DynamicFeatureFilter::classifyPointVisibility(
    const Eigen::Vector3d& p_w,
    const Eigen::Matrix4d& T_w_c,
    const Params& params) const
{
  if (!params.enable_visibility_evidence_gate) {
    return VisibilityClass::IN_CURRENT_VIEW;
  }

  if (!p_w.allFinite() || !T_w_c.allFinite()) {
    return VisibilityClass::UNKNOWN_VISIBILITY;
  }

  const Eigen::Vector4d p_w_h(p_w.x(), p_w.y(), p_w.z(), 1.0);
  const Eigen::Vector4d p_c_h = T_w_c.inverse() * p_w_h;
  if (!p_c_h.allFinite()) {
    return VisibilityClass::UNKNOWN_VISIBILITY;
  }

  const Eigen::Vector3d p_c = p_c_h.head<3>();
  const double depth = p_c.z();
  const double min_depth = std::max(0.0, params.visibility_min_depth);
  const double max_depth =
      std::max(min_depth, params.visibility_max_depth);
  if (!std::isfinite(depth) || depth <= 0.0 ||
      depth < min_depth || depth > max_depth) {
    return VisibilityClass::OUT_OF_CURRENT_VIEW;
  }

  const double half_h_fov =
      0.5 * degToRad(std::max(1e-3, params.visibility_horizontal_fov_deg));
  const double half_v_fov =
      0.5 * degToRad(std::max(1e-3, params.visibility_vertical_fov_deg));
  const double horizontal_angle = std::atan2(p_c.x(), depth);
  const double vertical_angle = std::atan2(p_c.y(), depth);

  if (std::abs(horizontal_angle) <= half_h_fov &&
      std::abs(vertical_angle) <= half_v_fov) {
    return VisibilityClass::IN_CURRENT_VIEW;
  }
  return VisibilityClass::OUT_OF_CURRENT_VIEW;
}

bool DynamicFeatureFilter::isPointInCurrentView(
    const Eigen::Vector3d& p_w,
    const Eigen::Matrix4d& T_w_c,
    const Params& params) const
{
  return classifyPointVisibility(p_w, T_w_c, params) ==
         VisibilityClass::IN_CURRENT_VIEW;
}

DynamicFeatureFilter::FilterResult DynamicFeatureFilter::filterCloud(
    const pcl::PointCloud<pcl::PointXYZRGB>& cloud_world,
    const Eigen::Matrix4d& T_w_c,
    double octomap_resolution)
{
  FilterResult result;
  result.kept_cloud.header = cloud_world.header;
  result.kept_cloud.height = 1;
  result.kept_cloud.is_dense = false;
  result.removed_cloud.header = cloud_world.header;
  result.removed_cloud.height = 1;
  result.removed_cloud.is_dense = false;

  result.kept_points.reserve(cloud_world.points.size());
  result.removed_points.reserve(cloud_world.points.size());
  result.kept_cloud.points.reserve(cloud_world.points.size());
  result.removed_cloud.points.reserve(cloud_world.points.size());

  const ros::Time cloud_stamp = cloudStampOrNow(cloud_world.header);
  {
    decayDynamicVoxelMemory(cloud_stamp);
  }

  Stats& stats = result.stats;
  stats.input_points = cloud_world.points.size();
  stats.dynamic_voxel_marks_from_boxes =
      stats_.dynamic_voxel_marks_from_boxes;

  std::vector<DynamicBox> active_boxes;
  {
    active_boxes = getActiveDynamicBoxesSnapshot();
  }
  const Eigen::Vector3d camera_w(
      T_w_c(0, 3),
      T_w_c(1, 3),
      T_w_c(2, 3));
  std::unordered_map<Node, VoxelFeatureQualityStats, NodeHash>
      feature_quality_this_frame;

  {
    for (const auto& p : cloud_world.points)
    {
      if (std::isnan(p.x) || std::isnan(p.y) || std::isnan(p.z)) {
        continue;
      }

      FilteredPoint fp;
      fp.point = p;
      fp.point_w = Eigen::Vector3d(p.x, p.y, p.z);
      fp.voxel = densityNodeFromWorldPoint(fp.point_w, octomap_resolution);
      fp.is_inlier = isRtabmapCurrentInlier(p);
      fp.is_outlier = isRtabmapOutlier(p);
      fp.visibility_class =
          classifyPointVisibility(fp.point_w, T_w_c, params_);
      fp.in_current_view =
          fp.visibility_class == VisibilityClass::IN_CURRENT_VIEW;
      fp.reason = FilterReason::KEEP;
      stats.valid_points++;

      switch (fp.visibility_class) {
        case VisibilityClass::IN_CURRENT_VIEW:
          stats.in_view_points++;
          break;
        case VisibilityClass::OUT_OF_CURRENT_VIEW:
          stats.out_of_view_points++;
          break;
        case VisibilityClass::UNKNOWN_VISIBILITY:
          stats.unknown_visibility_points++;
          break;
      }

      const bool visibility_gate_active =
          params_.enable_visibility_evidence_gate;
      const bool visible_for_evidence =
          !visibility_gate_active || fp.in_current_view;
      const bool label_evidence_allowed =
          visible_for_evidence ||
          !params_.treat_out_of_view_outliers_as_neutral;
      if (visibility_gate_active && !fp.in_current_view &&
          params_.treat_out_of_view_outliers_as_neutral) {
        if (fp.is_outlier) {
          stats.ignored_out_of_view_outliers++;
        } else if (!fp.is_inlier) {
          stats.ignored_out_of_view_unknowns++;
        }
      }

      VoxelFeatureQualityStats& quality =
          feature_quality_this_frame[fp.voxel];
      if (fp.is_inlier) {
        quality.inliers++;
      } else if (fp.is_outlier) {
        quality.outliers++;
      } else {
        quality.unknown++;
      }

      if (params_.enable_filter)
      {
        const bool inside_current_dynamic_box =
            visible_for_evidence &&
            isPointInsideDynamicBoxes(
                fp.point_w, active_boxes, params_.dynamic_box_padding_m);

        if (inside_current_dynamic_box)
        {
          fp.reason = FilterReason::REMOVE_CURRENT_INSIDE_DYNAMIC;
          markDynamicVoxel(
              fp.voxel, params_.dynamic_voxel_inside_feature_score);
          stats.dynamic_voxel_marks_from_inside_features++;
        }
        else
        {
          const bool occluded_by_current_dynamic_box =
              visible_for_evidence &&
              params_.enable_dynamic_occlusion_filter &&
              rayToPointIntersectsDynamicBoxes(
                  camera_w,
                  fp.point_w,
                  active_boxes);

          if (occluded_by_current_dynamic_box &&
              (params_.dynamic_occlusion_remove_inliers || !fp.is_inlier))
          {
            fp.reason = FilterReason::REMOVE_CURRENT_OCCLUDED_DYNAMIC;
            if (params_.enable_visibility_evidence_gate) {
              markDynamicVoxel(
                  fp.voxel, params_.dynamic_voxel_inside_feature_score);
              stats.dynamic_voxel_marks_from_occluded_features++;
            }
          }
          else if (params_.enable_dynamic_voxel_memory_filter &&
                   label_evidence_allowed &&
                   isDynamicVoxelContaminated(fp.voxel))
          {
            const bool is_unknown = !fp.is_inlier && !fp.is_outlier;

            if (fp.is_outlier) {
              fp.reason = FilterReason::REMOVE_DYNAMIC_RESIDUE_OUTLIER;
              addOutlierEvidenceToDynamicVoxel(fp.voxel);
              stats.dynamic_voxel_outlier_evidence++;
              if (visible_for_evidence) {
                stats.in_view_outliers_used_as_bad_evidence++;
              }
            } else if (is_unknown) {
              fp.reason = FilterReason::REMOVE_DYNAMIC_RESIDUE_UNKNOWN;
              addUnknownEvidenceToDynamicVoxel(fp.voxel);
              stats.dynamic_voxel_unknown_evidence++;
            } else if (fp.is_inlier && visible_for_evidence &&
                       params_.remove_suspicious_inliers) {
              if (!hasDynamicVoxelRecovered(fp.voxel)) {
                fp.reason = FilterReason::REMOVE_SUSPICIOUS_DYNAMIC_INLIER;
                addStableInlierEvidenceToDynamicVoxel(fp.voxel);
                stats.dynamic_voxel_inlier_recovery_evidence++;
                stats.in_view_inliers_used_as_static_evidence++;
              }
            }
          }
        }
      }

      if (fp.reason == FilterReason::KEEP)
      {
        quality.kept++;
        result.kept_cloud.points.push_back(fp.point);
        result.kept_points.push_back(fp);
        stats.kept_total++;

        if (fp.is_inlier) {
          stats.kept_inliers++;

          bool has_memory = false;
          {
            std::lock_guard<std::mutex> lock(dynamic_memory_mutex_);
            has_memory = dynamic_memory_.find(fp.voxel) != dynamic_memory_.end();
          }
          if (has_memory && visible_for_evidence) {
            addStableInlierEvidenceToDynamicVoxel(fp.voxel);
            stats.dynamic_voxel_inlier_recovery_evidence++;
            stats.in_view_inliers_used_as_static_evidence++;
          }
        } else if (fp.is_outlier) {
          stats.kept_outliers++;
        } else {
          stats.kept_unknown++;
        }
      }
      else
      {
        quality.removed++;
        result.removed_cloud.points.push_back(fp.point);
        result.removed_points.push_back(fp);
        stats.removed_total++;

        switch (fp.reason) {
          case FilterReason::REMOVE_CURRENT_INSIDE_DYNAMIC:
            stats.removed_current_inside_dynamic++;
            break;
          case FilterReason::REMOVE_CURRENT_OCCLUDED_DYNAMIC:
            stats.removed_current_occluded_dynamic++;
            break;
          case FilterReason::REMOVE_DYNAMIC_RESIDUE_OUTLIER:
            stats.removed_residue_outlier++;
            break;
          case FilterReason::REMOVE_DYNAMIC_RESIDUE_UNKNOWN:
            stats.removed_residue_unknown++;
            break;
          case FilterReason::REMOVE_SUSPICIOUS_DYNAMIC_INLIER:
            stats.removed_suspicious_inlier++;
            break;
          case FilterReason::KEEP:
            break;
        }
      }
    }
  }

  {
    result.kept_cloud.width = result.kept_cloud.points.size();
    result.removed_cloud.width = result.removed_cloud.points.size();
  }
  {
    pruneDynamicVoxelMemoryIfNeeded();
    stats.dynamic_memory_voxels = getDynamicVoxelMemorySize();
  }
  {
    std::lock_guard<std::mutex> lock(feature_quality_mutex_);
    latest_feature_quality_ = feature_quality_this_frame;
  }
  return result;
}

Node DynamicFeatureFilter::densityNodeFromWorldPoint(
    const Eigen::Vector3d& p,
    double resolution)
{
  if (resolution <= 0.0) {
    return Node(0, 0, 0);
  }

  const auto toIndex = [resolution](double v) -> int {
    if (v > 0.0) {
      return static_cast<int>(std::floor((v + resolution) / resolution));
    }
    return static_cast<int>(std::floor(v / resolution));
  };

  return Node(toIndex(p.x()), toIndex(p.y()), toIndex(p.z()));
}

Eigen::Vector3d DynamicFeatureFilter::densityNodeToWorldCenter(
    const Node& node,
    double resolution)
{
  const auto toCenter = [resolution](int idx) -> double {
    if (idx > 0) {
      return (static_cast<double>(idx) - 0.5) * resolution;
    }
    if (idx < 0) {
      return (static_cast<double>(idx) + 0.5) * resolution;
    }
    return 0.0;
  };

  return Eigen::Vector3d(
      toCenter(node.x),
      toCenter(node.y),
      toCenter(node.z));
}

void DynamicFeatureFilter::markDynamicVoxel(
    const Node& node,
    float score_increment)
{
  if (!params_.enable_dynamic_voxel_memory_filter) {
    return;
  }

  const ros::Time now = ros::Time::now();
  {
    std::lock_guard<std::mutex> lock(dynamic_memory_mutex_);
    DynamicVoxelState& state = dynamic_memory_[node];
    if (state.dynamic_marks == 0) {
      state.first_dynamic_seen = now;
      state.last_decay_update = now;
    } else {
      applyDynamicScoreDecayToState(state, params_, now);
    }

    state.dynamic_score =
        std::max(0.0f, state.dynamic_score + score_increment);
    state.dynamic_marks++;
    state.last_dynamic_seen = now;
    state.stable_inlier_hits = 0;
    state.short_dynamic_pass = isShortDynamicPass(state, params_);
  }

  pruneDynamicVoxelMemoryIfNeeded();
}

void DynamicFeatureFilter::markDynamicVoxelAtPoint(
    const Eigen::Vector3d& p_w,
    double resolution,
    float score_increment)
{
  markDynamicVoxel(
      densityNodeFromWorldPoint(p_w, resolution),
      score_increment);
}

void DynamicFeatureFilter::markDynamicBoxVoxels(
    const DynamicBox& box,
    double resolution)
{
  if (!params_.enable_dynamic_voxel_memory_filter) {
    return;
  }
  if (resolution <= 0.0) {
    ROS_WARN_STREAM_THROTTLE(
        1.0,
        "[view_planner] dynamic feature filter: cannot mark dynamic box "
            << box.id << " with non-positive resolution " << resolution);
    return;
  }

  last_resolution_ = resolution;

  Eigen::Vector3d p_min = Eigen::Vector3d::Zero();
  Eigen::Vector3d p_max = Eigen::Vector3d::Zero();

  if (box.oriented) {
    bool first = true;
    const Eigen::Vector3d half = 0.5 * box.size;
    for (int sx = -1; sx <= 1; sx += 2) {
      for (int sy = -1; sy <= 1; sy += 2) {
        for (int sz = -1; sz <= 1; sz += 2) {
          const Eigen::Vector3d p_local(
              sx * half.x(),
              sy * half.y(),
              sz * half.z());
          const Eigen::Vector3d p_w = box.center_w + box.R_w_box * p_local;
          if (first) {
            p_min = p_w;
            p_max = p_w;
            first = false;
          } else {
            p_min = p_min.cwiseMin(p_w);
            p_max = p_max.cwiseMax(p_w);
          }
        }
      }
    }
  } else {
    const Eigen::Vector3d half = 0.5 * box.size;
    p_min = box.center_w - half;
    p_max = box.center_w + half;
  }

  p_min -= Eigen::Vector3d::Constant(params_.dynamic_box_padding_m);
  p_max += Eigen::Vector3d::Constant(params_.dynamic_box_padding_m);

  const Node min_node = densityNodeFromWorldPoint(p_min, resolution);
  const Node max_node = densityNodeFromWorldPoint(p_max, resolution);

  const int min_x = std::min(min_node.x, max_node.x);
  const int max_x = std::max(min_node.x, max_node.x);
  const int min_y = std::min(min_node.y, max_node.y);
  const int max_y = std::max(min_node.y, max_node.y);
  const int min_z = std::min(min_node.z, max_node.z);
  const int max_z = std::max(min_node.z, max_node.z);

  const int64_t nx = static_cast<int64_t>(max_x) - min_x + 1;
  const int64_t ny = static_cast<int64_t>(max_y) - min_y + 1;
  const int64_t nz = static_cast<int64_t>(max_z) - min_z + 1;
  const int64_t voxel_count = nx * ny * nz;

  if (voxel_count >
      static_cast<int64_t>(params_.dynamic_box_mark_max_voxels_per_box))
  {
    ROS_WARN_STREAM_THROTTLE(
        1.0,
        "[view_planner] dynamic feature filter: skipping dynamic box "
            << box.id << " voxel marking because candidate count "
            << voxel_count << " exceeds limit "
            << params_.dynamic_box_mark_max_voxels_per_box
            << " skipped_due_to_max_voxel_cap=1");
    return;
  }

  const Eigen::Vector3d inflated_half =
      0.5 * box.size +
      Eigen::Vector3d::Constant(params_.dynamic_box_padding_m);

  size_t marks = 0;
  for (int ix = min_x; ix <= max_x; ++ix) {
    for (int iy = min_y; iy <= max_y; ++iy) {
      for (int iz = min_z; iz <= max_z; ++iz) {
        const Node node(ix, iy, iz);
        const Eigen::Vector3d center =
            densityNodeToWorldCenter(node, resolution);
        Eigen::Vector3d p_box;
        if (box.oriented) {
          p_box = box.R_w_box.transpose() * (center - box.center_w);
        } else {
          p_box = center - box.center_w;
        }

        if (std::abs(p_box.x()) <= inflated_half.x() &&
            std::abs(p_box.y()) <= inflated_half.y() &&
            std::abs(p_box.z()) <= inflated_half.z())
        {
          markDynamicVoxel(node, params_.dynamic_voxel_mark_score);
          marks++;
        }
      }
    }
  }

  stats_.dynamic_voxel_marks_from_boxes += marks;
  ROS_INFO_STREAM_THROTTLE(
      1.0,
      "[view_planner] dynamic feature filter: marked dynamic box voxels "
          << "box_id=" << box.id
          << " candidate_voxels=" << voxel_count
          << " voxels_marked=" << marks
          << " dynamic_memory_voxels=" << getDynamicVoxelMemorySize());
}

bool DynamicFeatureFilter::isDynamicVoxelContaminated(const Node& node) const
{
  if (!params_.enable_dynamic_voxel_memory_filter) {
    return false;
  }

  std::lock_guard<std::mutex> lock(dynamic_memory_mutex_);
  const auto it = dynamic_memory_.find(node);
  return it != dynamic_memory_.end() &&
         it->second.dynamic_score >=
             params_.dynamic_voxel_contaminated_threshold;
}

bool DynamicFeatureFilter::hasDynamicVoxelRecovered(const Node& node) const
{
  std::lock_guard<std::mutex> lock(dynamic_memory_mutex_);
  const auto it = dynamic_memory_.find(node);
  return it != dynamic_memory_.end() &&
         it->second.dynamic_score <= params_.dynamic_voxel_clear_threshold &&
         it->second.stable_inlier_hits >=
             params_.dynamic_voxel_stable_inliers_required;
}

float DynamicFeatureFilter::getVoxelDynamicRisk(const Node& node) const
{
  if (!params_.enable_dynamic_voxel_memory_filter) {
    return 0.0f;
  }

  std::lock_guard<std::mutex> lock(dynamic_memory_mutex_);
  const auto it = dynamic_memory_.find(node);
  if (it == dynamic_memory_.end()) {
    return 0.0f;
  }

  return computeVoxelDynamicRisk(it->second, params_);
}

float DynamicFeatureFilter::getVoxelStaticConfidence(const Node& node) const
{
  if (!params_.enable_dynamic_voxel_memory_filter) {
    return 1.0f;
  }

  std::lock_guard<std::mutex> lock(dynamic_memory_mutex_);
  const auto it = dynamic_memory_.find(node);
  if (it == dynamic_memory_.end()) {
    return 1.0f;
  }

  return computeVoxelStaticConfidence(it->second, params_);
}

float DynamicFeatureFilter::getVoxelDynamicRiskAtPoint(
    const Eigen::Vector3d& p,
    double resolution) const
{
  if (resolution <= 0.0) {
    return 0.0f;
  }

  return getVoxelDynamicRisk(densityNodeFromWorldPoint(p, resolution));
}

float DynamicFeatureFilter::getVoxelStaticConfidenceAtPoint(
    const Eigen::Vector3d& p,
    double resolution) const
{
  if (resolution <= 0.0) {
    return 1.0f;
  }

  return getVoxelStaticConfidence(densityNodeFromWorldPoint(p, resolution));
}

float DynamicFeatureFilter::getLocalDynamicRisk(
    const Eigen::Vector3d& p,
    double resolution,
    int radius_voxels) const
{
  if (!params_.enable_dynamic_voxel_memory_filter || resolution <= 0.0) {
    return 0.0f;
  }

  const Node center = densityNodeFromWorldPoint(p, resolution);
  const int radius = std::max(0, radius_voxels);
  float risk_sum = 0.0f;
  int known_voxels = 0;

  std::lock_guard<std::mutex> lock(dynamic_memory_mutex_);
  for (int dx = -radius; dx <= radius; ++dx) {
    for (int dy = -radius; dy <= radius; ++dy) {
      for (int dz = -radius; dz <= radius; ++dz) {
        const Node node(center.x + dx, center.y + dy, center.z + dz);
        const auto it = dynamic_memory_.find(node);
        if (it == dynamic_memory_.end()) {
          continue;
        }
        risk_sum += computeVoxelDynamicRisk(it->second, params_);
        known_voxels++;
      }
    }
  }

  if (known_voxels == 0) {
    return 0.0f;
  }
  return clampFloat(risk_sum / static_cast<float>(known_voxels), 0.0f, 1.0f);
}

float DynamicFeatureFilter::getLocalStaticConfidence(
    const Eigen::Vector3d& p,
    double resolution,
    int radius_voxels) const
{
  if (!params_.enable_dynamic_voxel_memory_filter || resolution <= 0.0) {
    return 1.0f;
  }

  const Node center = densityNodeFromWorldPoint(p, resolution);
  const int radius = std::max(0, radius_voxels);
  float confidence_sum = 0.0f;
  int known_voxels = 0;

  std::lock_guard<std::mutex> lock(dynamic_memory_mutex_);
  for (int dx = -radius; dx <= radius; ++dx) {
    for (int dy = -radius; dy <= radius; ++dy) {
      for (int dz = -radius; dz <= radius; ++dz) {
        const Node node(center.x + dx, center.y + dy, center.z + dz);
        const auto it = dynamic_memory_.find(node);
        if (it == dynamic_memory_.end()) {
          continue;
        }
        confidence_sum += computeVoxelStaticConfidence(it->second, params_);
        known_voxels++;
      }
    }
  }

  if (known_voxels == 0) {
    return 1.0f;
  }
  return clampFloat(
      confidence_sum / static_cast<float>(known_voxels), 0.0f, 1.0f);
}

bool DynamicFeatureFilter::getViewDynamicReliability(
    const Eigen::Vector3d& camera_w,
    const Eigen::Vector3d& target_w,
    double resolution,
    float* dynamic_risk,
    float* static_confidence) const
{
  if (dynamic_risk) {
    *dynamic_risk = 0.0f;
  }
  if (static_confidence) {
    *static_confidence = 1.0f;
  }
  if (!params_.enable_dynamic_voxel_memory_filter || resolution <= 0.0 ||
      !camera_w.allFinite() || !target_w.allFinite()) {
    return false;
  }

  Eigen::Vector3d forward = target_w - camera_w;
  const double forward_norm = forward.norm();
  if (!std::isfinite(forward_norm) || forward_norm <= 1e-6) {
    return false;
  }
  forward /= forward_norm;

  Eigen::Vector3d up_hint(0.0, 0.0, 1.0);
  if (std::abs(forward.dot(up_hint)) > 0.95) {
    up_hint = Eigen::Vector3d(0.0, 1.0, 0.0);
  }
  Eigen::Vector3d right = forward.cross(up_hint);
  const double right_norm = right.norm();
  if (!std::isfinite(right_norm) || right_norm <= 1e-6) {
    return false;
  }
  right /= right_norm;
  Eigen::Vector3d up = right.cross(forward);
  const double up_norm = up.norm();
  if (!std::isfinite(up_norm) || up_norm <= 1e-6) {
    return false;
  }
  up /= up_norm;

  const double half_h_fov =
      0.5 * degToRad(std::max(1e-3, params_.visibility_horizontal_fov_deg));
  const double half_v_fov =
      0.5 * degToRad(std::max(1e-3, params_.visibility_vertical_fov_deg));
  const double min_depth = std::max(0.0, params_.visibility_min_depth);
  const double max_depth =
      std::max(min_depth, params_.visibility_max_depth);

  float risk_sum = 0.0f;
  float confidence_sum = 0.0f;
  int visible_memory_voxels = 0;

  std::lock_guard<std::mutex> lock(dynamic_memory_mutex_);
  for (const auto& kv : dynamic_memory_) {
    const Eigen::Vector3d center =
        densityNodeToWorldCenter(kv.first, resolution);
    const Eigen::Vector3d rel = center - camera_w;
    const double depth = rel.dot(forward);
    if (!std::isfinite(depth) || depth <= 0.0 ||
        depth < min_depth || depth > max_depth) {
      continue;
    }

    const double horizontal_angle = std::atan2(rel.dot(right), depth);
    const double vertical_angle = std::atan2(rel.dot(up), depth);
    if (std::abs(horizontal_angle) > half_h_fov ||
        std::abs(vertical_angle) > half_v_fov) {
      continue;
    }

    risk_sum += computeVoxelDynamicRisk(kv.second, params_);
    confidence_sum += computeVoxelStaticConfidence(kv.second, params_);
    visible_memory_voxels++;
  }

  if (visible_memory_voxels == 0) {
    return false;
  }

  if (dynamic_risk) {
    *dynamic_risk =
        clampFloat(risk_sum / static_cast<float>(visible_memory_voxels),
                   0.0f,
                   1.0f);
  }
  if (static_confidence) {
    *static_confidence =
        clampFloat(confidence_sum / static_cast<float>(visible_memory_voxels),
                   0.0f,
                   1.0f);
  }
  return true;
}

void DynamicFeatureFilter::addOutlierEvidenceToDynamicVoxel(const Node& node)
{
  if (!params_.enable_dynamic_voxel_memory_filter) {
    return;
  }

  const ros::Time now = ros::Time::now();
  std::lock_guard<std::mutex> lock(dynamic_memory_mutex_);
  auto it = dynamic_memory_.find(node);
  if (it == dynamic_memory_.end()) {
    return;
  }

  DynamicVoxelState& state = it->second;
  applyDynamicScoreDecayToState(state, params_, now);
  state.outlier_hits++;
  state.dynamic_score =
      std::max(0.0f, state.dynamic_score + params_.dynamic_voxel_outlier_score);
  state.last_outlier_seen = now;
  decayStaticScoreOnBadEvidence(state, params_, now);
  state.short_dynamic_pass = isShortDynamicPass(state, params_);
}

void DynamicFeatureFilter::addUnknownEvidenceToDynamicVoxel(const Node& node)
{
  if (!params_.enable_dynamic_voxel_memory_filter) {
    return;
  }

  const ros::Time now = ros::Time::now();
  std::lock_guard<std::mutex> lock(dynamic_memory_mutex_);
  auto it = dynamic_memory_.find(node);
  if (it == dynamic_memory_.end()) {
    return;
  }

  DynamicVoxelState& state = it->second;
  applyDynamicScoreDecayToState(state, params_, now);
  state.unknown_hits++;
  state.dynamic_score =
      std::max(0.0f, state.dynamic_score + params_.dynamic_voxel_unknown_score);
  state.last_unknown_seen = now;
  decayStaticScoreOnBadEvidence(state, params_, now);
  state.short_dynamic_pass = isShortDynamicPass(state, params_);
}

void DynamicFeatureFilter::addStableInlierEvidenceToDynamicVoxel(
    const Node& node)
{
  if (!params_.enable_dynamic_voxel_memory_filter) {
    return;
  }

  const ros::Time now = ros::Time::now();
  std::lock_guard<std::mutex> lock(dynamic_memory_mutex_);
  auto it = dynamic_memory_.find(node);
  if (it == dynamic_memory_.end()) {
    return;
  }

  DynamicVoxelState& state = it->second;
  applyDynamicScoreDecayToState(state, params_, now);
  state.stable_inlier_hits++;
  state.dynamic_score =
      std::max(0.0f,
               state.dynamic_score - params_.dynamic_voxel_inlier_clear_score);
  state.last_inlier_seen = now;
  if (params_.enable_static_recovery_score) {
    const float max_static_score =
        std::max(0.0f, params_.dynamic_voxel_static_score_max);
    state.static_score =
        clampFloat(
            state.static_score +
                std::max(0.0f, params_.dynamic_voxel_static_score_gain),
            0.0f,
            max_static_score);
  }

  if (state.dynamic_score <= params_.dynamic_voxel_clear_threshold &&
      state.stable_inlier_hits >=
          params_.dynamic_voxel_stable_inliers_required)
  {
    expired_dynamic_voxels_.push_back(
        makeExpiredDynamicVoxel(it->first, state, params_, now));
    expired_dynamic_voxels_.back().should_clear_octomap = false;
    dynamic_memory_.erase(it);
  }
}

size_t DynamicFeatureFilter::getDynamicVoxelMemorySize() const
{
  std::lock_guard<std::mutex> lock(dynamic_memory_mutex_);
  return dynamic_memory_.size();
}

void DynamicFeatureFilter::decayDynamicVoxelMemory()
{
  decayDynamicVoxelMemory(ros::Time::now());
}

void DynamicFeatureFilter::decayDynamicVoxelMemory(const ros::Time& stamp)
{
  if (!params_.enable_dynamic_voxel_memory_filter ||
      !params_.enable_dynamic_voxel_time_decay)
  {
    return;
  }

  const ros::Time now = normalizedTimeOrNow(stamp);
  const double bad_hold_s =
      std::max(0.0, params_.dynamic_voxel_bad_evidence_hold_s);
  size_t decayed_voxels = 0;
  size_t expired_voxels = 0;
  size_t octomap_cleanup_candidates = 0;

  {
    std::lock_guard<std::mutex> lock(dynamic_memory_mutex_);
    for (auto it = dynamic_memory_.begin(); it != dynamic_memory_.end(); )
    {
      DynamicVoxelState& state = it->second;
      if (applyDynamicScoreDecayToState(state, params_, now)) {
        decayed_voxels++;
      }

      const bool short_pass = isShortDynamicPass(state, params_);
      state.short_dynamic_pass = short_pass;

      const double ttl_s =
          short_pass
              ? std::max(0.0, params_.dynamic_voxel_short_pass_ttl_s)
              : std::max(0.0, params_.dynamic_voxel_long_ttl_s);
      const double time_since_last_dynamic =
          secondsSinceOrInfinity(now, state.last_dynamic_seen);
      const bool recent_bad_evidence =
          isStampRecent(now, state.last_outlier_seen, bad_hold_s) ||
          isStampRecent(now, state.last_unknown_seen, bad_hold_s);

      const bool score_clear =
          state.dynamic_score < params_.dynamic_voxel_clear_threshold;
      const bool time_clear =
          time_since_last_dynamic > ttl_s && !recent_bad_evidence;
      const bool static_recovery_clear =
          hasRecoveredAsStatic(state, params_);

      if (score_clear || time_clear || static_recovery_clear)
      {
        ExpiredDynamicVoxel expired =
            makeExpiredDynamicVoxel(it->first, state, params_, now);
        if (static_recovery_clear) {
          expired.should_clear_octomap = false;
        }
        if (expired.should_clear_octomap) {
          octomap_cleanup_candidates++;
        }
        expired_dynamic_voxels_.push_back(expired);
        expired_voxels++;
        it = dynamic_memory_.erase(it);
      } else {
        ++it;
      }
    }
  }

  if (decayed_voxels > 0 || expired_voxels > 0) {
    ROS_DEBUG_STREAM_THROTTLE(
        5.0,
        "[view_planner][dyn_filter] decayed dynamic memory"
            << " decayed_voxels=" << decayed_voxels
            << " expired_voxels=" << expired_voxels
            << " octomap_cleanup_candidates="
            << octomap_cleanup_candidates
            << " remaining_voxels=" << getDynamicVoxelMemorySize());
  }
}

std::vector<DynamicFeatureFilter::ExpiredDynamicVoxel>
DynamicFeatureFilter::takeExpiredDynamicVoxels()
{
  std::vector<ExpiredDynamicVoxel> expired;
  std::lock_guard<std::mutex> lock(dynamic_memory_mutex_);
  expired.swap(expired_dynamic_voxels_);
  return expired;
}

std::vector<DynamicFeatureFilter::DynamicVoxelDebugInfo>
DynamicFeatureFilter::getDynamicVoxelDebugSnapshot(size_t max_voxels) const
{
  std::vector<DynamicVoxelDebugInfo> snapshot;
  if (!params_.enable_dynamic_voxel_memory_filter || max_voxels == 0) {
    return snapshot;
  }

  std::lock_guard<std::mutex> lock(dynamic_memory_mutex_);
  snapshot.reserve(std::min(max_voxels, dynamic_memory_.size()));
  for (const auto& kv : dynamic_memory_) {
    if (snapshot.size() >= max_voxels) {
      break;
    }

    const DynamicVoxelState& state = kv.second;
    DynamicVoxelDebugInfo info;
    info.node = kv.first;
    info.dynamic_score = state.dynamic_score;
    info.static_score = state.static_score;
    info.dynamic_risk = computeVoxelDynamicRisk(state, params_);
    info.static_confidence = computeVoxelStaticConfidence(state, params_);
    info.dynamic_marks = state.dynamic_marks;
    info.outlier_hits = state.outlier_hits;
    info.unknown_hits = state.unknown_hits;
    info.stable_inlier_hits = state.stable_inlier_hits;
    info.last_dynamic_seen = state.last_dynamic_seen;
    info.last_inlier_seen = state.last_inlier_seen;
    snapshot.push_back(info);
  }

  return snapshot;
}

void DynamicFeatureFilter::pruneDynamicVoxelMemoryIfNeeded()
{
  const ros::Time now = ros::Time::now();
  const int max_cells = params_.dynamic_voxel_max_cells;
  if (max_cells <= 0) {
    std::lock_guard<std::mutex> lock(dynamic_memory_mutex_);
    for (const auto& kv : dynamic_memory_) {
      ExpiredDynamicVoxel expired =
          makeExpiredDynamicVoxel(kv.first, kv.second, params_, now);
      expired.should_clear_octomap = false;
      expired_dynamic_voxels_.push_back(expired);
    }
    dynamic_memory_.clear();
    return;
  }

  std::lock_guard<std::mutex> lock(dynamic_memory_mutex_);
  if (dynamic_memory_.size() <= static_cast<size_t>(max_cells)) {
    return;
  }

  for (auto it = dynamic_memory_.begin(); it != dynamic_memory_.end(); )
  {
    const DynamicVoxelState& state = it->second;
    if (state.dynamic_score <= params_.dynamic_voxel_clear_threshold &&
        state.stable_inlier_hits >=
            params_.dynamic_voxel_stable_inliers_required)
    {
      ExpiredDynamicVoxel expired =
          makeExpiredDynamicVoxel(it->first, state, params_, now);
      expired.should_clear_octomap = false;
      expired_dynamic_voxels_.push_back(expired);
      it = dynamic_memory_.erase(it);
    } else {
      ++it;
    }
  }

  if (dynamic_memory_.size() <= static_cast<size_t>(max_cells)) {
    return;
  }

  struct PruneCandidate
  {
    Node node;
    float score;
    int stable_inliers;
  };

  std::vector<PruneCandidate> candidates;
  candidates.reserve(dynamic_memory_.size());
  for (const auto& kv : dynamic_memory_) {
    candidates.push_back(
        PruneCandidate{kv.first,
                       kv.second.dynamic_score,
                       kv.second.stable_inlier_hits});
  }

  std::sort(
      candidates.begin(),
      candidates.end(),
      [](const PruneCandidate& a, const PruneCandidate& b) {
        if (a.score != b.score) {
          return a.score < b.score;
        }
        return a.stable_inliers > b.stable_inliers;
      });

  size_t idx = 0;
  while (dynamic_memory_.size() > static_cast<size_t>(max_cells) &&
         idx < candidates.size())
  {
    const auto erase_it = dynamic_memory_.find(candidates[idx].node);
    if (erase_it != dynamic_memory_.end()) {
      ExpiredDynamicVoxel expired =
          makeExpiredDynamicVoxel(erase_it->first, erase_it->second, params_, now);
      expired.should_clear_octomap = false;
      expired_dynamic_voxels_.push_back(expired);
      dynamic_memory_.erase(erase_it);
    }
    idx++;
  }
}

void DynamicFeatureFilter::reset()
{
  params_ = Params();
  last_resolution_ = 0.0;
  stats_ = Stats();
  {
    std::lock_guard<std::mutex> lock(dynamic_boxes_mutex_);
    dynamic_boxes_.clear();
  }
  {
    std::lock_guard<std::mutex> lock(dynamic_memory_mutex_);
    dynamic_memory_.clear();
    expired_dynamic_voxels_.clear();
  }
  {
    std::lock_guard<std::mutex> lock(feature_quality_mutex_);
    latest_feature_quality_.clear();
  }
}

}  // namespace view_planner
