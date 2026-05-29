#ifndef VIEW_PLANNING_DYNAMIC_FEATURE_FILTER_H
#define VIEW_PLANNING_DYNAMIC_FEATURE_FILTER_H

#include <ros/ros.h>

#include <visualization_msgs/MarkerArray.h>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <tf/transform_listener.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cstddef>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "infomation_cal.h"

namespace view_planner
{

struct DynamicBox
{
  Eigen::Vector3d center_w = Eigen::Vector3d::Zero();
  Eigen::Vector3d size = Eigen::Vector3d::Zero();
  Eigen::Matrix3d R_w_box = Eigen::Matrix3d::Identity();
  ros::Time stamp;
  int id = 0;
  bool oriented = false;
};

struct DynamicVoxelState
{
  float dynamic_score = 0.0f;
  float static_score = 0.0f;

  int dynamic_marks = 0;
  int outlier_hits = 0;
  int unknown_hits = 0;
  int stable_inlier_hits = 0;
  int stable_inlier_frames = 0;

  ros::Time first_dynamic_seen;
  ros::Time last_dynamic_seen;
  ros::Time last_outlier_seen;
  ros::Time last_unknown_seen;
  ros::Time last_inlier_seen;
  ros::Time last_decay_update;

  bool short_dynamic_pass = false;
};

class DynamicFeatureFilter
{
public:
  struct Params
  {
    bool enable_filter = true;
    double dynamic_box_padding_m = 0.15;
    double dynamic_box_timeout_s = 1.2;
    bool enable_dynamic_occlusion_filter = true;
    bool dynamic_occlusion_remove_inliers = true;
    double dynamic_occlusion_padding_m = 0.05;
    double dynamic_occlusion_min_behind_m = 0.05;

    bool enable_dynamic_voxel_memory_filter = true;

    float dynamic_voxel_mark_score = 2.0f;
    float dynamic_voxel_inside_feature_score = 1.0f;
    float dynamic_voxel_outlier_score = 0.25f;
    float dynamic_voxel_unknown_score = 0.10f;
    float dynamic_voxel_inlier_clear_score = 0.20f;

    float dynamic_voxel_contaminated_threshold = 1.0f;
    float dynamic_voxel_clear_threshold = 0.20f;

    int dynamic_voxel_stable_inliers_required = 6;
    int dynamic_voxel_max_cells = 30000;
    int dynamic_box_mark_max_voxels_per_box = 5000;
    int feature_quality_min_points_per_voxel = 1;

    bool remove_suspicious_inliers = true;

    bool enable_static_recovery_score = true;
    float dynamic_voxel_static_score_gain = 0.25f;
    float dynamic_voxel_static_score_max = 5.0f;
    float dynamic_voxel_static_score_decay_on_bad_evidence = 0.80f;

    float dynamic_voxel_risk_epsilon = 1e-3f;
    float dynamic_voxel_outlier_confidence_weight = 0.50f;
    float dynamic_voxel_unknown_confidence_weight = 0.25f;

    bool enable_dynamic_voxel_time_decay = true;
    double dynamic_voxel_decay_tau_s = 8.0;
    double dynamic_voxel_short_pass_ttl_s = 5.0;
    double dynamic_voxel_long_ttl_s = 20.0;
    double dynamic_voxel_bad_evidence_hold_s = 6.0;

    int dynamic_voxel_short_pass_max_marks = 2;
    int dynamic_voxel_short_pass_max_outliers = 1;
    int dynamic_voxel_short_pass_max_unknowns = 2;

    bool enable_visibility_evidence_gate = true;
    double visibility_horizontal_fov_deg = 90.0;
    double visibility_vertical_fov_deg = 60.0;
    double visibility_min_depth = 0.1;
    double visibility_max_depth = 20.0;
    bool treat_out_of_view_outliers_as_neutral = true;
  };

  enum class FilterReason
  {
    KEEP = 0,
    REMOVE_CURRENT_INSIDE_DYNAMIC = 1,
    REMOVE_CURRENT_OCCLUDED_DYNAMIC = 2,
    REMOVE_DYNAMIC_RESIDUE_OUTLIER = 3,
    REMOVE_DYNAMIC_RESIDUE_UNKNOWN = 4,
    REMOVE_SUSPICIOUS_DYNAMIC_INLIER = 5
  };

  enum class VisibilityClass
  {
    IN_CURRENT_VIEW = 0,
    OUT_OF_CURRENT_VIEW = 1,
    UNKNOWN_VISIBILITY = 2
  };

  struct Stats
  {
    size_t input_points = 0;
    size_t valid_points = 0;

    size_t removed_total = 0;
    size_t removed_current_inside_dynamic = 0;
    size_t removed_current_occluded_dynamic = 0;
    size_t removed_residue_outlier = 0;
    size_t removed_residue_unknown = 0;
    size_t removed_suspicious_inlier = 0;

    size_t kept_total = 0;
    size_t kept_inliers = 0;
    size_t kept_outliers = 0;
    size_t kept_unknown = 0;

    size_t dynamic_voxel_marks_from_boxes = 0;
    size_t dynamic_voxel_marks_from_inside_features = 0;
    size_t dynamic_voxel_marks_from_occluded_features = 0;
    size_t dynamic_voxel_outlier_evidence = 0;
    size_t dynamic_voxel_unknown_evidence = 0;
    size_t dynamic_voxel_inlier_recovery_evidence = 0;

    size_t in_view_points = 0;
    size_t out_of_view_points = 0;
    size_t unknown_visibility_points = 0;
    size_t ignored_out_of_view_outliers = 0;
    size_t ignored_out_of_view_unknowns = 0;
    size_t in_view_outliers_used_as_bad_evidence = 0;
    size_t in_view_inliers_used_as_static_evidence = 0;

    size_t dynamic_memory_voxels = 0;
  };

  struct FilteredPoint
  {
    pcl::PointXYZRGB point;
    Eigen::Vector3d point_w = Eigen::Vector3d::Zero();
    Node voxel = Node(0, 0, 0);
    bool is_inlier = false;
    bool is_outlier = false;
    VisibilityClass visibility_class = VisibilityClass::UNKNOWN_VISIBILITY;
    bool in_current_view = false;
    FilterReason reason = FilterReason::KEEP;
  };

  struct FilterResult
  {
    pcl::PointCloud<pcl::PointXYZRGB> kept_cloud;
    pcl::PointCloud<pcl::PointXYZRGB> removed_cloud;
    std::vector<FilteredPoint> kept_points;
    std::vector<FilteredPoint> removed_points;
    Stats stats;
  };

  struct VoxelFeatureQualityStats
  {
    int inliers = 0;
    int outliers = 0;
    int unknown = 0;
    int kept = 0;
    int removed = 0;
  };

  struct ExpiredDynamicVoxel
  {
    Node node = Node(0, 0, 0);
    bool should_clear_octomap = false;
    ros::Time expired_at;
    float final_dynamic_score = 0.0f;
    float final_static_score = 0.0f;
    int dynamic_marks = 0;
    int stable_inlier_hits = 0;
  };

  struct DynamicVoxelDebugInfo
  {
    Node node = Node(0, 0, 0);
    float dynamic_score = 0.0f;
    float static_score = 0.0f;
    float dynamic_risk = 0.0f;
    float static_confidence = 1.0f;
    int dynamic_marks = 0;
    int outlier_hits = 0;
    int unknown_hits = 0;
    int stable_inlier_hits = 0;
    ros::Time last_dynamic_seen;
    ros::Time last_inlier_seen;
  };

  DynamicFeatureFilter();

  void setParams(const Params& params);
  Params& params();
  const Params& params() const;

  bool updateDynamicBoxesFromMarkers(
      const visualization_msgs::MarkerArray& msg,
      const std::string& world_frame,
      tf::TransformListener* tf_listener);

  std::vector<DynamicBox> getActiveDynamicBoxesSnapshot() const;

  FilterResult filterCloud(
      const pcl::PointCloud<pcl::PointXYZRGB>& cloud_world,
      const Eigen::Matrix4d& T_w_c,
      double octomap_resolution);

  bool segmentIntersectsDynamicBoxBeforePoint(
      const Eigen::Vector3d& camera_w,
      const Eigen::Vector3d& point_w,
      const DynamicBox& box) const;
  bool rayToPointIntersectsDynamicBoxes(
      const Eigen::Vector3d& camera_w,
      const Eigen::Vector3d& point_w,
      const std::vector<DynamicBox>& boxes) const;

  VisibilityClass classifyPointVisibility(
      const Eigen::Vector3d& p_w,
      const Eigen::Matrix4d& T_w_c,
      const Params& params) const;
  bool isPointInCurrentView(
      const Eigen::Vector3d& p_w,
      const Eigen::Matrix4d& T_w_c,
      const Params& params) const;

  static Node densityNodeFromWorldPoint(
      const Eigen::Vector3d& p,
      double resolution);
  static Eigen::Vector3d densityNodeToWorldCenter(
      const Node& node,
      double resolution);

  void markDynamicVoxel(const Node& node, float score_increment);
  void markDynamicVoxelAtPoint(
      const Eigen::Vector3d& p_w,
      double resolution,
      float score_increment);
  void markDynamicBoxVoxels(
      const DynamicBox& box,
      double resolution);

  bool isDynamicVoxelContaminated(const Node& node) const;
  bool hasDynamicVoxelRecovered(const Node& node) const;
  float getVoxelDynamicRisk(const Node& node) const;
  float getVoxelStaticConfidence(const Node& node) const;
  float getVoxelDynamicRiskAtPoint(
      const Eigen::Vector3d& p,
      double resolution) const;
  float getVoxelStaticConfidenceAtPoint(
      const Eigen::Vector3d& p,
      double resolution) const;
  float getLocalDynamicRisk(
      const Eigen::Vector3d& p,
      double resolution,
      int radius_voxels) const;
  float getLocalStaticConfidence(
      const Eigen::Vector3d& p,
      double resolution,
      int radius_voxels) const;
  bool getViewDynamicReliability(
      const Eigen::Vector3d& camera_w,
      const Eigen::Vector3d& target_w,
      double resolution,
      float* dynamic_risk,
      float* static_confidence) const;

  void addOutlierEvidenceToDynamicVoxel(const Node& node);
  void addUnknownEvidenceToDynamicVoxel(const Node& node);
  void addStableInlierEvidenceToDynamicVoxel(const Node& node);

  size_t getDynamicVoxelMemorySize() const;
  void decayDynamicVoxelMemory(const ros::Time& now);
  void decayDynamicVoxelMemory();
  std::vector<ExpiredDynamicVoxel> takeExpiredDynamicVoxels();
  std::vector<DynamicVoxelDebugInfo> getDynamicVoxelDebugSnapshot(
      size_t max_voxels) const;
  void pruneDynamicVoxelMemoryIfNeeded();

  void reset();

private:
  Params params_;
  mutable std::mutex dynamic_boxes_mutex_;
  std::vector<DynamicBox> dynamic_boxes_;

  mutable std::mutex dynamic_memory_mutex_;
  std::unordered_map<Node, DynamicVoxelState, NodeHash> dynamic_memory_;
  std::vector<ExpiredDynamicVoxel> expired_dynamic_voxels_;
  mutable std::mutex feature_quality_mutex_;
  std::unordered_map<Node, VoxelFeatureQualityStats, NodeHash>
      latest_feature_quality_;
  double last_resolution_ = 0.0;
  Stats stats_;
};

}  // namespace view_planner

#endif  // VIEW_PLANNING_DYNAMIC_FEATURE_FILTER_H
