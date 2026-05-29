/* @file igo_planner.cpp
 * @author Zhihao Wang(19B953031@stu.hit.edu.cn), Haoyao Chen(hychen5@hit.edu.cn), Shiwu Zhang, Yunjiang Lou. 
 * @date 2023-05-20
 * 
 * @copyright Copyright (c) 2023, nROS-Lab, HITsz
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

* This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more details.

* You should have received a copy of the GNU General Public License along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

#include <algorithm>   // για std::min / std::max
#include <cmath>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <ros/ros.h>

#include "igo_planner.h"
#include "dynamic_feature_filter.h"
#include "esdf_query.h"   // safety::IEsdfQuery + VoxbloxEsdfQuery type
#include "safety_layer.h"

inline float clampf(float v, float lo, float hi) {
  return std::max(lo, std::min(v, hi));
}

// smooth camera distance weight
static inline float w_cam_smooth(float d)
{
  // Camera distance policy:
  // - below 1.0m: reject
  // - 1.0..1.6m: usable with neutral weight
  // - 1.6..4.0m: fixed bonus
  // - 4.0..6.0m: usable with moderate penalty
  // - above 6.0m: still usable but clearly downweighted
  const float d_reject = 2.0f;
  const float d_neutral = 2.0f;
  const float d_bonus_end = 4.0f;
  const float d_far_end = 6.0f;

  if (d < d_reject) return 0.0f;
  if (d < d_neutral) return 1.0f;
  if (d < d_bonus_end) return 1.6f;
  if (d <= d_far_end) return 0.8f;
  return 0.5f;
}

// Simplified occupied-surface view preference:
// alpha is measured between the viewing ray and the surface plane
// (0 deg = grazing, 90 deg = frontal). We only keep a distance-dependent
// upper envelope: close surfaces require shallow viewing, while farther
// surfaces quickly relax toward frontal observations.
static inline float alpha_max_from_distance_(float d_cam)
{
  const float deg_to_rad = (float)M_PI / 180.0f;
  const float alpha_cap_deg = 90.0f;
  const float distance_m = std::max(0.0f, d_cam);
  const float alpha_max_deg = std::pow(distance_m * 0.7f, 3.0f);
  return std::min(alpha_cap_deg, alpha_max_deg) * deg_to_rad;
}

static inline float minimum_surface_view_distance_m_()
{
  return 0.0f;
}

static inline float gateNot(bool bad) { return bad ? 0.0f : 1.0f; }

static inline float direction_shape_from_cos_(float cos_theta)
{
  const float q = 0.5f * (1.0f + clampf(cos_theta, -1.0f, 1.0f));
  const float w_min = 0.1f;
  const float gamma = 3.0f;
  return w_min + (1.0f - w_min) * std::pow(q, gamma);
}

static inline float score_aware_direction_multiplier_(float cos_theta,
                                                      float lambda,
                                                      float S_hat)
{
  if (lambda <= 0.0f) return 1.0f;
  const float f = direction_shape_from_cos_(cos_theta);
  const float alpha = 1.0f;
  const float exponent = lambda * (1.0f + alpha * S_hat);
  return std::pow(f, exponent);
}

// Shared planner state used by helper utilities defined early in this file.
Eigen::Vector3d current_position_;
static Eigen::Vector3d g_prev_view_point(0,0,0);
static bool g_have_prev_view = false;
static bool g_grid_frame_locked = false;
static Eigen::Vector3d g_grid_forward_axis(1.0, 0.0, 0.0);
static Eigen::Vector3d g_grid_lateral_axis(0.0, 1.0, 0.0);
static float g_i_raw_now = 0.0f;
static float g_i_raw_min = std::numeric_limits<float>::infinity();
static float g_i_raw_max = -std::numeric_limits<float>::infinity();
static bool g_candidate_wcam_pruning_enabled = true;
static float g_candidate_wcam_pruning_min_wcam = 0.95f;

enum class CandidateOcclusionMode
{
  EXACT,
  WBAD_GATE,
  OFF
};

static CandidateOcclusionMode g_candidate_occlusion_mode =
    CandidateOcclusionMode::WBAD_GATE;
static std::string g_candidate_occlusion_mode_name = "wbad_gate";
static float g_wbad_candidate_occlusion_margin_m = 0.25f;
static bool g_wbad_candidate_occlusion_use_neighbor_bins = true;
static int g_wbad_candidate_occlusion_neighbor_radius_bins = 1;
static bool g_compare_wbad_gate_to_exact_occlusion = false;
static int g_compare_wbad_gate_to_exact_max_candidates = 20;

struct CandidateOcclusionFrameStats
{
  int total = 0;
  int exact_calls = 0;
  int wbad_calls = 0;
  int off_calls = 0;
  int exact_rejected = 0;
  int wbad_rejected = 0;
  int info_gain_skipped = 0;
  int compare_checked = 0;
  int compare_agree = 0;
  int compare_exact_only_occluded = 0;
  int compare_wbad_only_occluded = 0;
};

static CandidateOcclusionFrameStats g_candidate_occlusion_frame_stats;

static inline bool normalize_xy_dir_(Eigen::Vector3d* v)
{
  if (!v) return false;
  v->z() = 0.0;
  const double n = v->norm();
  if (n < 1e-3) return false;
  *v /= n;
  v->z() = 0.0;
  return true;
}

static inline bool dynamicEscapeModeActive_();
static inline float candidateWCamPruningMinForCurrentMode_();

static inline bool candidatePassesWCamPruning_(float w_cam)
{
  if (!g_candidate_wcam_pruning_enabled) return true;
  return std::isfinite(w_cam) &&
         w_cam >= candidateWCamPruningMinForCurrentMode_();
}

static inline bool candidatePassesWCamPruning_(const Eigen::Vector3d& p,
                                               float* w_cam_out = nullptr)
{
  const float d_cam = static_cast<float>((p - current_position_).norm());
  const float w_cam = w_cam_smooth(d_cam);
  if (w_cam_out) *w_cam_out = w_cam;
  return candidatePassesWCamPruning_(w_cam);
}

static inline bool candidatePassesWBadPruning_(float w_bad)
{
  return std::isfinite(w_bad) && w_bad > 1e-6f;
}

static inline bool get_camera_look_xy_(Eigen::Vector3d* v)
{
  if (!v) return false;
  *v = g_T_w_c_igo.block<3,3>(0,0).col(0);
  return normalize_xy_dir_(v);
}

static inline float angle_abs_xy_rad_(const Eigen::Vector3d& a,
                                      const Eigen::Vector3d& b)
{
  Eigen::Vector3d a_xy = a;
  Eigen::Vector3d b_xy = b;
  if (!normalize_xy_dir_(&a_xy) || !normalize_xy_dir_(&b_xy)) {
    return 0.0f;
  }
  const float dot_ab = clampf((float)a_xy.dot(b_xy), -1.0f, 1.0f);
  return std::acos(dot_ab);
}

static inline float look_direction_linear_multiplier_(const Eigen::Vector3d& p)
{
  Eigen::Vector3d look_xy;
  if (!get_camera_look_xy_(&look_xy)) return 1.0f;

  Eigen::Vector3d d = p - current_position_;
  if (!normalize_xy_dir_(&d)) return 1.0f;

  const float theta_rad = angle_abs_xy_rad_(look_xy, d);
  const float theta_deg = theta_rad * 180.0f / (float)M_PI;
  if (theta_deg > 45.0f) return 0.0f;

  const float penalty = clampf(0.01f * theta_deg, 0.0f, 1.0f);
  return clampf(1.0f - penalty, 0.0f, 1.0f);
}

static void LockGridFrameOnce_()
{
  if (g_grid_frame_locked) {
    Dir_search = g_grid_forward_axis;
    return;
  }

  Eigen::Vector3d forward_axis = Body_dir_avg;
  const char* source = "motion_heading";
  bool have_axis = normalize_xy_dir_(&forward_axis);

  if (!have_axis) {
    Eigen::Vector3d cam_fwd = g_T_w_c_igo.block<3,3>(0,0).col(0);
    source = "camera_forward";
    have_axis = normalize_xy_dir_(&cam_fwd);
    if (have_axis) forward_axis = cam_fwd;
  }

  if (!have_axis) {
    source = "world_x_fallback";
    forward_axis = Eigen::Vector3d(1.0, 0.0, 0.0);
  }

  Eigen::Vector3d lateral_axis(-forward_axis.y(), forward_axis.x(), 0.0);
  if (!normalize_xy_dir_(&lateral_axis)) {
    forward_axis = Eigen::Vector3d(1.0, 0.0, 0.0);
    lateral_axis = Eigen::Vector3d(0.0, 1.0, 0.0);
    source = "world_xy_fallback";
  }

  g_grid_forward_axis = forward_axis;
  g_grid_lateral_axis = lateral_axis;
  g_grid_frame_locked = true;
  Dir_search = g_grid_forward_axis;

  ROS_WARN_STREAM("[GRID_FRAME_LOCKED]"
    << " source=" << source
    << " forward=(" << g_grid_forward_axis.transpose() << ")"
    << " lateral=(" << g_grid_lateral_axis.transpose() << ")");
}

vector<Eigen::Vector3d> Sample_points;
vector<Eigen::Vector3d> Anchor_points;
int Anchor_index = 0;

Eigen::Matrix3d Rot_90;
Eigen::Vector3d Dir_search;
Eigen::Vector3d Body_dir_avg(1, 0, 0);
Eigen::Vector3d Body_dir_init(1, 0, 0);
std::list<Eigen::Vector3d> Dir_queue(5, Body_dir);
Eigen::Vector3d Body_dir(1, 0, 0);

Eigen::Matrix3d R3_world_robot_curr;

vector<bool> Anchor_points_fixed(1000, false);
std::vector<Eigen::Vector3d> bp_position_sequence; // mpc优化点序列
std::vector<Eigen::Vector3d> Candidate_AP_vec_g;
std::vector<safety::State> Candidate_AP_state_g;
std::vector<uint8_t> Candidate_AP_debug_state_g;

static std::vector<float> g_theta_row;   // θ per candidate for current sampling row
std::vector<float> Candidate_AP_score_g;
static std::vector<float> Candidate_AP_i_raw_g;
std::vector<float> Candidate_AP_raw_score_g;
std::vector<float> Candidate_AP_wbad_g;
std::vector<float> Candidate_AP_dynamic_reliability_weight_g;
std::vector<float> Candidate_AP_reliability_boundary_bonus_g;
std::vector<float> Candidate_AP_reliability_boundary_gate_g;
std::vector<float> Candidate_AP_reliability_motion_gate_g;
std::vector<float> Candidate_AP_theta_motion_deg_g;
std::vector<float> Candidate_AP_escape_score_g;
std::vector<float> Candidate_AP_escape_threat_g;
std::vector<float> Candidate_AP_escape_clearance_gate_g;
std::vector<float> Candidate_AP_escape_lateral_gate_g;
std::vector<int> Candidate_AP_escape_side_g;
std::vector<float> Candidate_AP_reveal_score_g;
std::vector<uint8_t> Candidate_AP_is_escape_injected_g;
static std::vector<float> Candidate_AP_dynamic_risk_g;
static std::vector<float> Candidate_AP_static_confidence_g;
static std::vector<float> Candidate_AP_wdyn_g;
static std::vector<float> Candidate_AP_wstatic_g;
std::vector<Eigen::Vector3d> WBad_ray_end_pts_g;
std::vector<Eigen::Vector3d> WBad_ray_hit_pts_g;
std::vector<float> WBad_ray_hit_dist_g;
std::vector<float> WBad_ray_gate_g;
std::vector<uint8_t> WBad_ray_has_hit_g;
std::vector<float> Candidate_AP_wcam_g;
std::vector<uint8_t> Candidate_AP_active_g;
std::vector<uint8_t> Candidate_AP_gate_front_g;
static std::vector<float> Candidate_AP_good_region_score_g; // info-only positive support for region extraction
std::vector<Eigen::Vector3d> Candidate_AP_good_region_outline_pts_g;
std::vector<Eigen::Vector3d> Candidate_AP_good_region_centroids_g;
std::vector<int> Candidate_AP_good_region_sizes_g;
std::vector<Eigen::Vector3d> Candidate_AP_good_region_core_pts_g;
std::vector<float> Candidate_AP_good_region_core_dist_g;
std::vector<int> Candidate_AP_good_region_core_region_ids_g;

// ==========================
// Candidate grid dimensions (rows x cols)
// ==========================
static int g_grid_rows = 0;
static int g_grid_cols = 0;

// Full-grid geometry gate populated from an independent ESDF ray fan.
static std::vector<float> g_wbad2d;

// WBad is rebuilt every planning step. These parameters only reduce the work
// done inside that per-step build; they do not introduce frame caching.
static bool g_wbad_active_sector_enabled = true;
static int g_wbad_min_ray_count = 36;
static int g_wbad_max_ray_count = 96;
static int g_wbad_neighbor_bins = 1;

// WBad-only ray marching. Hard safety/candidate occlusion checks keep their
// original fixed-step behavior.
static bool g_wbad_adaptive_ray_marching = true;
static float g_wbad_ray_step_min_m = 0.06f;
static float g_wbad_ray_step_max_m = 0.30f;
static float g_wbad_clearance_step_scale = 0.70f;

// Cache only reuses recent normal-based surface gates for the same surface
// voxel. New surface voxels still execute surface_view_gate_from_surface_point_.
static bool g_wbad_surface_gate_cache_enabled = true;
static double g_wbad_surface_gate_cache_timeout_s = 1.0;
static int g_wbad_surface_gate_cache_max_cells = 10000;

// Default off to avoid duplicating ESDF normal work in visualization. The
// planner-side WBad gate computation is unaffected.
static bool g_wbad_visualization_recompute_normals = false;

struct WBadSurfaceGateCacheCell
{
  float gate = 1.0f;
  ros::Time stamp;
};

static std::mutex g_wbad_surface_gate_cache_mutex;
static std::unordered_map<Node, WBadSurfaceGateCacheCell, NodeHash>
    g_wbad_surface_gate_cache;

static inline int idx2d(int r, int c) { return r * g_grid_cols + c; }

static int wrapWBadBin_(int bin, int ray_count)
{
  if (ray_count <= 0) return 0;
  while (bin < 0) bin += ray_count;
  while (bin >= ray_count) bin -= ray_count;
  return bin;
}

static int angleToWBadBin_(double angle_rad, int ray_count)
{
  double a = angle_rad;
  while (a < 0.0) a += 2.0 * M_PI;
  while (a >= 2.0 * M_PI) a -= 2.0 * M_PI;

  const int bin = static_cast<int>(std::floor(
      a / (2.0 * M_PI) * static_cast<double>(ray_count)));
  return wrapWBadBin_(bin, ray_count);
}

// ==========================
// Continuous directional-bias strength (GLOBAL per planning step)
// ==========================
static float g_back_strength = 1.0f;   // continuous lambda in [0,1]
static constexpr float kFrontStatsS = 1.6f;   // meters ahead along heading
// ===============================
// Safety (ESDF) backend pointers (injected from view_planning.cpp)
// ===============================
static const safety::IEsdfQuery* g_esdf_backend = nullptr;
static safety::Params g_safety_params_local;  // default {0.6, 1.15}
static const view_planner::DynamicFeatureFilter* g_dynamic_feature_filter = nullptr;
static DynamicReliabilityScoringParams g_dynamic_reliability_params;
static DynamicEscapeScoringParams g_dynamic_escape_params;

enum class PlannerScoringMode
{
  NORMAL_EXPLORATION,
  DYNAMIC_VISUAL_ESCAPE
};

struct DynamicEscapeContext
{
  bool active = false;
  float threat = 0.0f;

  int primary_box_id = -1;
  Eigen::Vector3d object_center = Eigen::Vector3d::Zero();
  Eigen::Vector3d object_center_pred = Eigen::Vector3d::Zero();
  Eigen::Vector3d object_velocity = Eigen::Vector3d::Zero();
  Eigen::Vector3d object_dir_from_camera = Eigen::Vector3d::Zero();

  int committed_side = 0; // +1 left, -1 right, 0 none
  ros::Time active_since;
  ros::Time last_active_time;
  ros::Time side_commit_until;
  float best_left_score = 0.0f;
  float best_right_score = 0.0f;

  Eigen::Vector3d object_size = Eigen::Vector3d::Zero();
  float primary_distance_m = 0.0f;
  float primary_angle_deg = 180.0f;
  float background_reveal_potential = 0.0f;
  bool background_reveal_valid = false;
};

struct PreviousDynamicBoxState
{
  Eigen::Vector3d center = Eigen::Vector3d::Zero();
  Eigen::Vector3d size = Eigen::Vector3d::Zero();
  ros::Time stamp;
};

static DynamicEscapeContext g_dynamic_escape_context;
static PlannerScoringMode g_planner_scoring_mode =
    PlannerScoringMode::NORMAL_EXPLORATION;
static std::unordered_map<int, PreviousDynamicBoxState> g_prev_dynamic_boxes;
static int g_dynamic_escape_injected_candidate_count = 0;
static int g_dynamic_escape_injected_exact_rejected_count = 0;
static int g_dynamic_escape_injected_safety_wcam_rejected_count = 0;
static int g_dynamic_escape_injected_invalid_rejected_count = 0;
static float g_dynamic_escape_best_injected_score = -1e9f;

static inline bool dynamicEscapeModeActive_()
{
  return g_planner_scoring_mode ==
             PlannerScoringMode::DYNAMIC_VISUAL_ESCAPE &&
         g_dynamic_escape_context.active;
}

static inline float candidateWCamPruningMinForCurrentMode_()
{
  return dynamicEscapeModeActive_()
             ? g_dynamic_escape_params.escape_wcam_min
             : g_candidate_wcam_pruning_min_wcam;
}

struct DynamicReliabilityWeights
{
  float dynamic_risk = 0.0f;
  float static_confidence = 1.0f;
  float w_dyn = 1.0f;
  float w_static = 1.0f;
};

struct DynamicReliabilityFrameStats
{
  int scored_candidates = 0;
  int dynamic_weight_below_half = 0;
  double dynamic_risk_sum = 0.0;
  double static_confidence_sum = 0.0;
};

static DynamicReliabilityFrameStats g_dynamic_reliability_frame_stats;

struct ReliabilityBoundaryExplorationFrameStats
{
  int red_candidates = 0;
  int green_boundary_candidates = 0;
  float max_boundary_bonus = 0.0f;
};

static ReliabilityBoundaryExplorationFrameStats
    g_reliability_boundary_exploration_frame_stats;

void set_esdf_query_backend(const safety::IEsdfQuery* q) {
  g_esdf_backend = q;
}

void set_safety_params(const safety::Params& p) {
  g_safety_params_local = p;
}

void set_dynamic_reliability_scoring_params(
    const DynamicReliabilityScoringParams& p)
{
  g_dynamic_reliability_params = p;
  g_dynamic_reliability_params.dynamic_reliability_radius_voxels =
      std::max(0, g_dynamic_reliability_params.dynamic_reliability_radius_voxels);
  g_dynamic_reliability_params.dynamic_penalty_gain =
      std::max(0.0f, g_dynamic_reliability_params.dynamic_penalty_gain);
  g_dynamic_reliability_params.min_dynamic_weight =
      clampf(g_dynamic_reliability_params.min_dynamic_weight, 0.0f, 1.0f);
  g_dynamic_reliability_params.min_static_weight =
      clampf(g_dynamic_reliability_params.min_static_weight, 0.0f, 1.0f);
  g_dynamic_reliability_params.max_static_weight =
      std::max(
          g_dynamic_reliability_params.min_static_weight,
          g_dynamic_reliability_params.max_static_weight);
  g_dynamic_reliability_params.reliability_boundary_red_threshold =
      clampf(
          g_dynamic_reliability_params.reliability_boundary_red_threshold,
          0.0f,
          1.0f);
  g_dynamic_reliability_params.reliability_boundary_green_threshold =
      clampf(
          g_dynamic_reliability_params.reliability_boundary_green_threshold,
          0.0f,
          1.0f);
  if (g_dynamic_reliability_params.reliability_boundary_green_threshold <
      g_dynamic_reliability_params.reliability_boundary_red_threshold) {
    g_dynamic_reliability_params.reliability_boundary_green_threshold =
        g_dynamic_reliability_params.reliability_boundary_red_threshold;
  }
  g_dynamic_reliability_params.reliability_boundary_radius_cells =
      std::max(
          0,
          g_dynamic_reliability_params.reliability_boundary_radius_cells);
  g_dynamic_reliability_params.reliability_boundary_exploration_gain =
      std::max(
          0.0f,
          g_dynamic_reliability_params.reliability_boundary_exploration_gain);
  g_dynamic_reliability_params.reliability_boundary_exploration_cap_ratio =
      std::max(
          0.0f,
          g_dynamic_reliability_params
              .reliability_boundary_exploration_cap_ratio);
  g_dynamic_reliability_params
      .reliability_boundary_motion_theta_start_deg =
      clampf(
          g_dynamic_reliability_params
              .reliability_boundary_motion_theta_start_deg,
          0.0f,
          180.0f);
  g_dynamic_reliability_params
      .reliability_boundary_motion_theta_end_deg =
      clampf(
          g_dynamic_reliability_params
              .reliability_boundary_motion_theta_end_deg,
          0.0f,
          180.0f);
  if (g_dynamic_reliability_params
          .reliability_boundary_motion_theta_end_deg <
      g_dynamic_reliability_params
          .reliability_boundary_motion_theta_start_deg) {
    g_dynamic_reliability_params
        .reliability_boundary_motion_theta_end_deg =
        g_dynamic_reliability_params
            .reliability_boundary_motion_theta_start_deg;
  }
}

void set_dynamic_escape_scoring_params(
    const DynamicEscapeScoringParams& p)
{
  g_dynamic_escape_params = p;
  g_dynamic_escape_params.activation_threat =
      clampf(g_dynamic_escape_params.activation_threat, 0.0f, 1.0f);
  g_dynamic_escape_params.release_threat =
      clampf(g_dynamic_escape_params.release_threat, 0.0f, 1.0f);
  if (g_dynamic_escape_params.release_threat >
      g_dynamic_escape_params.activation_threat) {
    g_dynamic_escape_params.release_threat =
        g_dynamic_escape_params.activation_threat;
  }
  g_dynamic_escape_params.hold_time_s =
      std::max(0.0f, g_dynamic_escape_params.hold_time_s);
  g_dynamic_escape_params.max_object_distance_m =
      std::max(0.1f, g_dynamic_escape_params.max_object_distance_m);
  g_dynamic_escape_params.front_angle_deg =
      clampf(g_dynamic_escape_params.front_angle_deg, 1.0f, 179.0f);
  g_dynamic_escape_params.prediction_time_s =
      std::max(0.0f, g_dynamic_escape_params.prediction_time_s);
  g_dynamic_escape_params.escape_gain =
      std::max(0.0f, g_dynamic_escape_params.escape_gain);
  g_dynamic_escape_params.reveal_gain =
      std::max(0.0f, g_dynamic_escape_params.reveal_gain);
  g_dynamic_escape_params.info_gain_weight =
      std::max(0.0f, g_dynamic_escape_params.info_gain_weight);
  g_dynamic_escape_params.boundary_weight =
      std::max(0.0f, g_dynamic_escape_params.boundary_weight);
  g_dynamic_escape_params.lateral_gamma =
      std::max(0.1f, g_dynamic_escape_params.lateral_gamma);
  g_dynamic_escape_params.projected_clearance_margin_deg =
      std::max(0.0f, g_dynamic_escape_params.projected_clearance_margin_deg);
  g_dynamic_escape_params.escape_wcam_min =
      clampf(g_dynamic_escape_params.escape_wcam_min, 0.0f, 2.0f);
  g_dynamic_escape_params.min_relax =
      clampf(g_dynamic_escape_params.min_relax, 0.0f, 1.0f);
  g_dynamic_escape_params.min_evidence_gate =
      clampf(g_dynamic_escape_params.min_evidence_gate, 0.0f, 1.0f);
  g_dynamic_escape_params.min_size_gate =
      clampf(g_dynamic_escape_params.min_size_gate, 0.0f, 1.0f);
  g_dynamic_escape_params.side_commit_time_s =
      std::max(0.0f, g_dynamic_escape_params.side_commit_time_s);
  g_dynamic_escape_params.side_switch_ratio =
      std::max(1.0f, g_dynamic_escape_params.side_switch_ratio);
  g_dynamic_escape_params.wrong_side_penalty =
      clampf(g_dynamic_escape_params.wrong_side_penalty, 0.0f, 1.0f);
  auto sanitize_offsets = [](std::vector<float>* offsets,
                             const std::vector<float>& fallback) {
    if (!offsets) return;
    std::vector<float> clean;
    for (float v : *offsets) {
      if (std::isfinite(v)) {
        clean.push_back(v);
      }
    }
    if (clean.empty()) {
      clean = fallback;
    }
    *offsets = clean;
  };
  sanitize_offsets(
      &g_dynamic_escape_params.lateral_offsets,
      std::vector<float>{0.6f, 1.0f, 1.4f, 2.0f});
  sanitize_offsets(
      &g_dynamic_escape_params.forward_offsets,
      std::vector<float>{-0.4f, 0.0f, 0.4f, 0.8f});
}

void setDynamicFeatureFilter(
    const view_planner::DynamicFeatureFilter* filter)
{
  g_dynamic_feature_filter = filter;
}

void set_candidate_wcam_pruning(bool enabled, float min_wcam)
{
  g_candidate_wcam_pruning_enabled = enabled;
  g_candidate_wcam_pruning_min_wcam = clampf(min_wcam, 0.0f, 2.0f);
}

void set_candidate_occlusion_params(const CandidateOcclusionParams& p)
{
  if (p.mode == "exact") {
    g_candidate_occlusion_mode = CandidateOcclusionMode::EXACT;
    g_candidate_occlusion_mode_name = "exact";
  } else if (p.mode == "wbad_gate") {
    g_candidate_occlusion_mode = CandidateOcclusionMode::WBAD_GATE;
    g_candidate_occlusion_mode_name = "wbad_gate";
  } else if (p.mode == "off") {
    g_candidate_occlusion_mode = CandidateOcclusionMode::OFF;
    g_candidate_occlusion_mode_name = "off";
  } else {
    ROS_WARN_STREAM_ONCE(
        "[view_planner] Invalid planner/candidate_occlusion_mode='"
        << p.mode << "', falling back to wbad_gate");
    g_candidate_occlusion_mode = CandidateOcclusionMode::WBAD_GATE;
    g_candidate_occlusion_mode_name = "wbad_gate";
  }

  g_wbad_candidate_occlusion_margin_m =
      std::max(0.0f, p.wbad_margin_m);
  g_wbad_candidate_occlusion_use_neighbor_bins = p.use_neighbor_bins;
  g_wbad_candidate_occlusion_neighbor_radius_bins =
      std::max(0, p.neighbor_radius_bins);
  g_compare_wbad_gate_to_exact_occlusion =
      p.compare_wbad_gate_to_exact;
}

void set_wbad_optimization_params(const WBadOptimizationParams& p)
{
  g_wbad_active_sector_enabled = p.active_sector_enabled;
  g_wbad_min_ray_count = p.min_ray_count;
  g_wbad_max_ray_count = p.max_ray_count;
  g_wbad_neighbor_bins = p.neighbor_bins;

  g_wbad_adaptive_ray_marching = p.adaptive_ray_marching;
  g_wbad_ray_step_min_m = p.ray_step_min_m;
  g_wbad_ray_step_max_m = p.ray_step_max_m;
  g_wbad_clearance_step_scale = p.clearance_step_scale;

  g_wbad_surface_gate_cache_enabled = p.surface_gate_cache_enabled;
  g_wbad_surface_gate_cache_timeout_s = p.surface_gate_cache_timeout_s;
  g_wbad_surface_gate_cache_max_cells = p.surface_gate_cache_max_cells;

  g_wbad_visualization_recompute_normals = p.visualization_recompute_normals;

  // Keep all optimization params in safe ranges. Setting
  // wbad_active_sector_enabled=false, wbad_adaptive_ray_marching=false,
  // wbad_surface_gate_cache_enabled=false, wbad_max_ray_count high, and
  // wbad_visualization_recompute_normals=true approximates the old behavior.
  g_wbad_min_ray_count = std::max(8, g_wbad_min_ray_count);
  g_wbad_max_ray_count = std::max(g_wbad_min_ray_count, g_wbad_max_ray_count);
  g_wbad_neighbor_bins = std::max(0, g_wbad_neighbor_bins);

  g_wbad_ray_step_min_m = std::max(0.01f, g_wbad_ray_step_min_m);
  g_wbad_ray_step_max_m = std::max(g_wbad_ray_step_min_m, g_wbad_ray_step_max_m);
  g_wbad_clearance_step_scale = std::max(0.05f, g_wbad_clearance_step_scale);

  g_wbad_surface_gate_cache_timeout_s =
      std::max(0.0, g_wbad_surface_gate_cache_timeout_s);

  g_wbad_surface_gate_cache_max_cells =
      std::max(100, g_wbad_surface_gate_cache_max_cells);
}

bool get_wbad_visualization_recompute_normals()
{
  return g_wbad_visualization_recompute_normals;
}

float get_back_strength()
{
  return g_back_strength; // 0..1
}

static DynamicReliabilityWeights computeDynamicReliabilityWeights(
    const Eigen::Vector3d& p)
{
  DynamicReliabilityWeights weights;
  if (!g_dynamic_reliability_params.enable_dynamic_reliability_scoring ||
      g_dynamic_feature_filter == nullptr ||
      Octomap_Resolution_ <= 0.0)
  {
    return weights;
  }

  const int radius =
      std::max(0, g_dynamic_reliability_params.dynamic_reliability_radius_voxels);
  float risk = 0.0f;
  float confidence = 1.0f;
  const bool have_view_reliability =
      g_dynamic_feature_filter->getViewDynamicReliability(
          current_position_,
          p,
          Octomap_Resolution_,
          &risk,
          &confidence);
  if (!have_view_reliability) {
    risk =
        g_dynamic_feature_filter->getLocalDynamicRisk(
            p, Octomap_Resolution_, radius);
    confidence =
        g_dynamic_feature_filter->getLocalStaticConfidence(
            p, Octomap_Resolution_, radius);
  }

  weights.dynamic_risk = clampf(risk, 0.0f, 1.0f);
  weights.static_confidence = clampf(confidence, 0.0f, 1.0f);
  // Planner reliability extends the base score; W_cam and WBad are early
  // candidate-grid filters and are not multiplied into utility.
  // U_base(q) = IG(q) * W_dyn(q) * W_static(q).
  weights.w_dyn =
      clampf(
          1.0f -
              g_dynamic_reliability_params.dynamic_penalty_gain *
                  weights.dynamic_risk,
          g_dynamic_reliability_params.min_dynamic_weight,
          1.0f);
  weights.w_static =
      clampf(
          g_dynamic_reliability_params.min_static_weight +
              (1.0f - g_dynamic_reliability_params.min_static_weight) *
                  weights.static_confidence,
          g_dynamic_reliability_params.min_static_weight,
          g_dynamic_reliability_params.max_static_weight);

  return weights;
}

static void recordDynamicReliabilityStats_(
    const DynamicReliabilityWeights& weights)
{
  if (!g_dynamic_reliability_params.enable_dynamic_reliability_scoring ||
      g_dynamic_feature_filter == nullptr)
  {
    return;
  }

  g_dynamic_reliability_frame_stats.scored_candidates++;
  g_dynamic_reliability_frame_stats.dynamic_risk_sum += weights.dynamic_risk;
  g_dynamic_reliability_frame_stats.static_confidence_sum +=
      weights.static_confidence;
  if (weights.w_dyn < 0.5f) {
    g_dynamic_reliability_frame_stats.dynamic_weight_below_half++;
  }
}

static void logDynamicReliabilitySummary_(int best_i)
{
  (void)best_i;
}

static inline float clamp01_(float v)
{
  return clampf(v, 0.0f, 1.0f);
}

static inline float smootherstep01_(float x)
{
  const float t = clamp01_(x);
  return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

static inline float lerpf_(float a, float b, float t)
{
  const float u = clamp01_(t);
  return a + (b - a) * u;
}

static inline float cross2d_(const Eigen::Vector3d& a,
                             const Eigen::Vector3d& b)
{
  return static_cast<float>(a.x() * b.y() - a.y() * b.x());
}

static float estimateDynamicEscapeBackgroundRevealPotential_(
    const DynamicEscapeContext& ctx,
    bool* valid_out = nullptr)
{
  if (valid_out) *valid_out = false;
  if (!ctx.object_center_pred.allFinite()) {
    return 0.0f;
  }

  Eigen::Vector3d d_current = ctx.object_center_pred - current_position_;
  d_current.z() = 0.0;
  if (!normalize_xy_dir_(&d_current)) {
    return 0.0f;
  }

  const float depths[] = {0.8f, 1.2f, 1.6f, 2.0f, 2.6f};
  float useful_sum = 0.0f;
  int useful_count = 0;
  for (float depth : depths) {
    Eigen::Vector3d p_bg =
        ctx.object_center_pred + static_cast<double>(depth) * d_current;
    p_bg.z() = ctx.object_center_pred.z();
    if (!p_bg.allFinite()) continue;

    const float info =
        std::log1p(std::max(0.0f, Get_Neighbor_Info(p_bg)));
    float static_confidence = 1.0f;
    float dynamic_penalty = 1.0f;
    if (g_dynamic_feature_filter != nullptr && Octomap_Resolution_ > 0.0) {
      float risk = 0.0f;
      float conf = 1.0f;
      if (g_dynamic_feature_filter->getViewDynamicReliability(
              current_position_,
              p_bg,
              Octomap_Resolution_,
              &risk,
              &conf)) {
        static_confidence = clampf(conf, 0.0f, 1.0f);
        dynamic_penalty = 1.0f - clampf(risk, 0.0f, 1.0f);
      } else {
        const int radius =
            std::max(
                0,
                g_dynamic_reliability_params.dynamic_reliability_radius_voxels);
        risk =
            g_dynamic_feature_filter->getLocalDynamicRisk(
                p_bg, Octomap_Resolution_, radius);
        conf =
            g_dynamic_feature_filter->getLocalStaticConfidence(
                p_bg, Octomap_Resolution_, radius);
        static_confidence = clampf(conf, 0.0f, 1.0f);
        dynamic_penalty = 1.0f - clampf(risk, 0.0f, 1.0f);
      }
    }

    useful_sum +=
        clampf(info / 3.0f, 0.0f, 1.0f) *
        static_confidence *
        dynamic_penalty;
    ++useful_count;
  }

  if (useful_count <= 0) {
    return 0.0f;
  }
  if (valid_out) *valid_out = true;
  return clampf(useful_sum / static_cast<float>(useful_count), 0.0f, 1.0f);
}

static void BuildDynamicEscapeContext_()
{
  const ros::Time now = ros::Time::now();
  const DynamicEscapeContext prev_context = g_dynamic_escape_context;
  g_planner_scoring_mode = PlannerScoringMode::NORMAL_EXPLORATION;
  const char* reason = "inactive_low_threat";

  auto clear_context = [&]() {
    g_dynamic_escape_context = DynamicEscapeContext();
    g_planner_scoring_mode = PlannerScoringMode::NORMAL_EXPLORATION;
  };

  if (!g_dynamic_escape_params.enable_dynamic_escape_scoring ||
      g_dynamic_feature_filter == nullptr) {
    clear_context();
    g_prev_dynamic_boxes.clear();
    return;
  }

  auto hold_previous_context = [&](const char* hold_reason) {
    (void)hold_reason;
    DynamicEscapeContext held = prev_context;
    held.active = true;
    held.threat =
        std::max(held.threat, g_dynamic_escape_params.release_threat);
    g_dynamic_escape_context = held;
    g_planner_scoring_mode = PlannerScoringMode::DYNAMIC_VISUAL_ESCAPE;
  };

  const std::vector<view_planner::DynamicBox> boxes =
      g_dynamic_feature_filter->getActiveDynamicBoxesSnapshot();
  if (boxes.empty()) {
    if (prev_context.active && !prev_context.last_active_time.isZero()) {
      const double held_s = (now - prev_context.last_active_time).toSec();
      if (held_s <= g_dynamic_escape_params.hold_time_s) {
        hold_previous_context("held_box_dropout");
        return;
      }
    }
    reason = prev_context.active ? "released" : "inactive_no_boxes";
    clear_context();
    g_prev_dynamic_boxes.clear();
    return;
  }

  Eigen::Vector3d forward_xy;
  if (!get_camera_look_xy_(&forward_xy)) {
    forward_xy = Body_dir_avg;
    if (!normalize_xy_dir_(&forward_xy)) {
      forward_xy = Eigen::Vector3d(1.0, 0.0, 0.0);
    }
  }

  DynamicEscapeContext best_context;
  bool have_primary = false;
  float best_threat = -1.0f;
  std::unordered_map<int, uint8_t> active_ids;

  for (const auto& box : boxes) {
    active_ids[box.id] = 1;

    const ros::Time stamp = box.stamp.isZero() ? now : box.stamp;
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
    const auto prev_it = g_prev_dynamic_boxes.find(box.id);
    if (prev_it != g_prev_dynamic_boxes.end() &&
        !prev_it->second.stamp.isZero() &&
        !stamp.isZero()) {
      const double dt = (stamp - prev_it->second.stamp).toSec();
      if (dt > 1e-3 && dt < 5.0 &&
          box.center_w.allFinite() &&
          prev_it->second.center.allFinite()) {
        velocity = (box.center_w - prev_it->second.center) / dt;
      }
    }

    PreviousDynamicBoxState prev_state;
    prev_state.center = box.center_w;
    prev_state.size = box.size;
    prev_state.stamp = stamp;
    g_prev_dynamic_boxes[box.id] = prev_state;

    const Eigen::Vector3d predicted =
        box.center_w + velocity * g_dynamic_escape_params.prediction_time_s;
    Eigen::Vector3d to_object = predicted - current_position_;
    to_object.z() = 0.0;
    const double distance = to_object.norm();
    if (distance < 1e-3 ||
        distance > g_dynamic_escape_params.max_object_distance_m) {
      continue;
    }

    Eigen::Vector3d object_dir = to_object;
    if (!normalize_xy_dir_(&object_dir)) {
      continue;
    }

    const float angle_deg =
        angle_abs_xy_rad_(forward_xy, object_dir) *
        180.0f / static_cast<float>(M_PI);
    if (angle_deg > g_dynamic_escape_params.front_angle_deg) {
      continue;
    }

    const float radius_xy =
        0.5f *
        std::sqrt(
            static_cast<float>(
                box.size.x() * box.size.x() +
                box.size.y() * box.size.y()));
    const float half_angle =
        std::atan2(radius_xy, static_cast<float>(distance));
    const float distance_gate =
        1.0f -
        clampf(
            static_cast<float>(
                distance / g_dynamic_escape_params.max_object_distance_m),
            0.0f,
            1.0f);
    const float angle_gate =
        1.0f -
        clampf(
            angle_deg / g_dynamic_escape_params.front_angle_deg,
            0.0f,
            1.0f);
    const float size_gate = clampf(half_angle / 0.35f, 0.0f, 1.0f);

    float evidence_gate = 1.0f;
    if (Octomap_Resolution_ > 0.0) {
      float risk = 0.0f;
      float confidence = 1.0f;
      if (g_dynamic_feature_filter->getViewDynamicReliability(
              current_position_,
              predicted,
              Octomap_Resolution_,
              &risk,
              &confidence)) {
        evidence_gate = clampf(risk, 0.0f, 1.0f);
      }
    }

    const float threat =
        angle_gate *
        distance_gate *
        std::max(g_dynamic_escape_params.min_size_gate, size_gate) *
        std::max(g_dynamic_escape_params.min_evidence_gate, evidence_gate);

    if (threat > best_threat) {
      best_threat = threat;
      have_primary = true;
      best_context.active = true;
      best_context.threat = clampf(threat, 0.0f, 1.0f);
      best_context.primary_box_id = box.id;
      best_context.object_center = box.center_w;
      best_context.object_center_pred = predicted;
      best_context.object_velocity = velocity;
      best_context.object_dir_from_camera = object_dir;
      best_context.object_size = box.size;
      best_context.primary_distance_m = static_cast<float>(distance);
      best_context.primary_angle_deg = angle_deg;
      bool reveal_valid = false;
      best_context.background_reveal_potential =
          estimateDynamicEscapeBackgroundRevealPotential_(
              best_context, &reveal_valid);
      best_context.background_reveal_valid = reveal_valid;
    }
  }

  for (auto it = g_prev_dynamic_boxes.begin();
       it != g_prev_dynamic_boxes.end();) {
    if (active_ids.find(it->first) == active_ids.end()) {
      it = g_prev_dynamic_boxes.erase(it);
    } else {
      ++it;
    }
  }

  bool next_active = false;
  DynamicEscapeContext next_context;

  if (have_primary &&
      best_context.threat >= g_dynamic_escape_params.activation_threat) {
    next_active = true;
    reason = prev_context.active ? "held_low_threat" : "activated";
    next_context = best_context;
    next_context.active_since =
        prev_context.active ? prev_context.active_since : now;
    next_context.last_active_time = now;
  } else if (prev_context.active && have_primary &&
             best_context.threat >
                 g_dynamic_escape_params.release_threat) {
    next_active = true;
    reason = "held_low_threat";
    next_context = best_context;
    next_context.active_since = prev_context.active_since;
    next_context.last_active_time = now;
  } else if (prev_context.active &&
             prev_context.primary_box_id >= 0 &&
             !prev_context.last_active_time.isZero()) {
    const double held_s = (now - prev_context.last_active_time).toSec();
    if (held_s <= g_dynamic_escape_params.hold_time_s) {
      next_active = true;
      reason = "held_low_threat";
      next_context = prev_context;
      next_context.active = true;
      next_context.threat =
          std::max(
              prev_context.threat,
              g_dynamic_escape_params.release_threat);
    }
  }

  if (!next_active) {
    reason = prev_context.active ? "released" : "inactive_low_threat";
    clear_context();
    g_prev_dynamic_boxes.clear();
  } else {
    if (prev_context.active &&
        prev_context.primary_box_id == next_context.primary_box_id) {
      next_context.committed_side = prev_context.committed_side;
      next_context.side_commit_until = prev_context.side_commit_until;
    } else {
      next_context.committed_side = 0;
      next_context.side_commit_until = ros::Time();
    }
    g_dynamic_escape_context = next_context;
    g_dynamic_escape_context.active = true;
    g_planner_scoring_mode = PlannerScoringMode::DYNAMIC_VISUAL_ESCAPE;
  }

  (void)reason;
}

static float computeDynamicEscapeScore_(const Eigen::Vector3d& candidate,
                                        float* clearance_gate_out = nullptr,
                                        float* lateral_gate_out = nullptr,
                                        int* side_out = nullptr)
{
  if (clearance_gate_out) *clearance_gate_out = 0.0f;
  if (lateral_gate_out) *lateral_gate_out = 0.0f;
  if (side_out) *side_out = 0;
  if (!dynamicEscapeModeActive_()) {
    return 0.0f;
  }

  const Eigen::Vector3d c = current_position_;
  const Eigen::Vector3d q = candidate;
  const Eigen::Vector3d o = g_dynamic_escape_context.object_center_pred;

  Eigen::Vector3d r = o - c;
  Eigen::Vector3d u = q - c;
  r.z() = 0.0;
  u.z() = 0.0;
  if (!normalize_xy_dir_(&r) || !normalize_xy_dir_(&u)) {
    return 0.0f;
  }

  const float cos_towards =
      clampf(static_cast<float>(u.dot(r)), -1.0f, 1.0f);
  const float lateral = std::fabs(cross2d_(u, r));
  const float towards_gate =
      1.0f - clampf(cos_towards, 0.0f, 1.0f);
  const float lateral_gate =
      std::pow(
          clampf(lateral, 0.0f, 1.0f),
          g_dynamic_escape_params.lateral_gamma);

  Eigen::Vector3d current_to_object = o - c;
  Eigen::Vector3d candidate_to_object = o - q;
  current_to_object.z() = 0.0;
  candidate_to_object.z() = 0.0;
  const double dist_current = current_to_object.norm();
  if (dist_current < 1e-3 ||
      !normalize_xy_dir_(&current_to_object) ||
      !normalize_xy_dir_(&candidate_to_object)) {
    return 0.0f;
  }

  const float radius_xy =
      0.5f *
      std::sqrt(
          static_cast<float>(
              g_dynamic_escape_context.object_size.x() *
                  g_dynamic_escape_context.object_size.x() +
              g_dynamic_escape_context.object_size.y() *
                  g_dynamic_escape_context.object_size.y()));
  const float box_half_angle =
      std::atan2(radius_xy, static_cast<float>(dist_current));
  const float parallax_angle =
      angle_abs_xy_rad_(current_to_object, candidate_to_object);
  const float required_angle =
      std::max(
          1e-3f,
          box_half_angle +
              g_dynamic_escape_params.projected_clearance_margin_deg *
                  static_cast<float>(M_PI) / 180.0f);
  const float clearance_gate =
      smootherstep01_(parallax_angle / required_angle);

  Eigen::Vector3d baseline_v = q - c;
  baseline_v.z() = 0.0;
  const float baseline =
      static_cast<float>(baseline_v.head<2>().norm());
  const float baseline_gate = clampf(baseline / 1.0f, 0.0f, 1.0f);

  // Convention: +1 is left of the current object ray, -1 is right.
  const float side_cross = cross2d_(r, u);
  int side = 0;
  if (side_cross > 1e-4f) {
    side = 1;
  } else if (side_cross < -1e-4f) {
    side = -1;
  }

  float score =
      clampf(g_dynamic_escape_context.threat, 0.0f, 1.0f) *
      lateral_gate *
      towards_gate *
      clearance_gate *
      baseline_gate;

  if (clearance_gate_out) *clearance_gate_out = clearance_gate;
  if (lateral_gate_out) *lateral_gate_out = lateral_gate;
  if (side_out) *side_out = side;
  return clampf(score, 0.0f, 1.0f);
}

static float computeDynamicRevealScore_(const Eigen::Vector3d& candidate,
                                        float clearance_gate_hint,
                                        float i_norm,
                                        float w_static)
{
  if (!dynamicEscapeModeActive_()) {
    return 0.0f;
  }
  if (!candidate.allFinite()) {
    return 0.0f;
  }

  const Eigen::Vector3d c = current_position_;
  const Eigen::Vector3d q = candidate;
  const Eigen::Vector3d o = g_dynamic_escape_context.object_center_pred;
  if (!c.allFinite() || !o.allFinite()) {
    return 0.0f;
  }

  float clearance_gate = clampf(clearance_gate_hint, 0.0f, 1.0f);
  Eigen::Vector3d d_current = o - c;
  Eigen::Vector3d d_candidate = o - q;
  d_current.z() = 0.0;
  d_candidate.z() = 0.0;
  const double dist_current = d_current.norm();
  if (dist_current > 1e-3 &&
      normalize_xy_dir_(&d_current) &&
      normalize_xy_dir_(&d_candidate)) {
    const float radius_xy =
        0.5f *
        std::sqrt(
            static_cast<float>(
                g_dynamic_escape_context.object_size.x() *
                    g_dynamic_escape_context.object_size.x() +
                g_dynamic_escape_context.object_size.y() *
                    g_dynamic_escape_context.object_size.y()));
    const float box_half_angle =
        std::atan2(radius_xy, static_cast<float>(dist_current));
    const float angular_shift =
        angle_abs_xy_rad_(d_current, d_candidate);
    const float required_shift =
        std::max(
            1e-3f,
            box_half_angle +
                g_dynamic_escape_params.projected_clearance_margin_deg *
                    static_cast<float>(M_PI) / 180.0f);
    clearance_gate = smootherstep01_(angular_shift / required_shift);
  }

  float useful_background = 0.0f;
  if (g_dynamic_escape_context.background_reveal_valid) {
    useful_background =
        clampf(g_dynamic_escape_context.background_reveal_potential, 0.0f, 1.0f);
  } else {
    // Fallback only when background sampling was unavailable. This keeps reveal
    // bounded and prevents it from replacing the explicit parallax term.
    useful_background =
        clampf((std::max(0.0f, i_norm) / 3.0f) *
                   clampf(w_static, 0.0f, 1.0f),
               0.0f,
               1.0f);
  }

  const float reveal =
      clampf(clearance_gate, 0.0f, 1.0f) *
      useful_background;
  return clampf(reveal, 0.0f, 1.0f);
}

static void relaxDynamicEscapePenalties_(float p_dir_normal,
                                         float p_look_normal,
                                         float* p_dir_out,
                                         float* p_look_out)
{
  if (p_dir_out) *p_dir_out = p_dir_normal;
  if (p_look_out) *p_look_out = p_look_normal;
  if (!dynamicEscapeModeActive_()) {
    return;
  }

  const float relax =
      std::max(
          g_dynamic_escape_params.min_relax,
          clampf(g_dynamic_escape_context.threat, 0.0f, 1.0f));
  if (p_dir_out && g_dynamic_escape_params.relax_direction_penalty) {
    *p_dir_out = lerpf_(p_dir_normal, 1.0f, relax);
  }
  if (p_look_out && g_dynamic_escape_params.relax_look_penalty) {
    *p_look_out = lerpf_(p_look_normal, 1.0f, relax);
  }
}

static bool candidatePassesFilteredGridForBoundary_(int id)
{
  if (id < 0) return false;
  if (id >= static_cast<int>(Candidate_AP_active_g.size()) ||
      Candidate_AP_active_g[id] == 0) {
    return false;
  }
  if (id >= static_cast<int>(Candidate_AP_debug_state_g.size())) {
    return false;
  }
  const uint8_t dbg = Candidate_AP_debug_state_g[id];
  return dbg != DBG_OCCLUDED &&
         dbg != DBG_WCAM_PRUNED &&
         dbg != DBG_WBAD_PRUNED &&
         dbg != DBG_OCCUPIED_NEAR;
}

static float angleDegXY_(const Eigen::Vector3d& a,
                         const Eigen::Vector3d& b)
{
  Eigen::Vector3d ax = a;
  Eigen::Vector3d bx = b;
  if (!normalize_xy_dir_(&ax) || !normalize_xy_dir_(&bx)) {
    return 180.0f;
  }
  const float dot_ab = clampf(static_cast<float>(ax.dot(bx)), -1.0f, 1.0f);
  return std::acos(dot_ab) * 180.0f / static_cast<float>(M_PI);
}

static float motionAlignmentGate_(float theta_motion_deg)
{
  const float theta_start =
      g_dynamic_reliability_params
          .reliability_boundary_motion_theta_start_deg;
  const float theta_end =
      g_dynamic_reliability_params
          .reliability_boundary_motion_theta_end_deg;
  if (theta_end <= theta_start + 1e-3f) {
    return theta_motion_deg <= theta_start ? 1.0f : 0.0f;
  }
  const float t = (theta_motion_deg - theta_start) /
                  (theta_end - theta_start);
  return 1.0f - smootherstep01_(t);
}

static float reliabilityBoundaryGate_(int row,
                                      int col,
                                      const std::vector<uint8_t>& red_cells)
{
  const int radius =
      g_dynamic_reliability_params.reliability_boundary_radius_cells;
  if (radius <= 0 || row < 0 || col < 0 ||
      row >= g_grid_rows || col >= g_grid_cols) {
    return 0.0f;
  }

  int nearest_red = radius + 1;
  for (int dr = -radius; dr <= radius; ++dr) {
    const int rr = row + dr;
    if (rr < 0 || rr >= g_grid_rows) continue;
    for (int dc = -radius; dc <= radius; ++dc) {
      const int cc = col + dc;
      if (cc < 0 || cc >= g_grid_cols) continue;
      const int d = std::max(std::abs(dr), std::abs(dc));
      if (d <= 0 || d > radius) continue;
      const int nid = idx2d(rr, cc);
      if (nid < 0 || nid >= static_cast<int>(red_cells.size())) continue;
      if (red_cells[nid] == 0) continue;
      nearest_red = std::min(nearest_red, d);
    }
  }

  if (nearest_red > radius) return 0.0f;
  if (nearest_red <= 1 || radius <= 1) return 1.0f;

  const float t =
      static_cast<float>(nearest_red - 1) /
      static_cast<float>(std::max(1, radius - 1));
  return 1.0f - smootherstep01_(t);
}

static void ApplyDynamicReliabilityBoundaryExploration_()
{
  Candidate_AP_reliability_boundary_bonus_g.clear();
  Candidate_AP_reliability_boundary_gate_g.clear();
  Candidate_AP_reliability_motion_gate_g.clear();
  Candidate_AP_theta_motion_deg_g.clear();
  g_reliability_boundary_exploration_frame_stats =
      ReliabilityBoundaryExplorationFrameStats();

  auto fill_zero_boundary_debug = [&]() {
    const size_t n = Candidate_AP_vec_g.size();
    Candidate_AP_reliability_boundary_bonus_g.assign(n, 0.0f);
    Candidate_AP_reliability_boundary_gate_g.assign(n, 0.0f);
    Candidate_AP_reliability_motion_gate_g.assign(n, 0.0f);
    Candidate_AP_theta_motion_deg_g.assign(n, 180.0f);
  };

  if (!g_dynamic_reliability_params
           .enable_dynamic_reliability_boundary_exploration) {
    fill_zero_boundary_debug();
    return;
  }
  if (!g_dynamic_reliability_params.enable_dynamic_reliability_scoring) {
    fill_zero_boundary_debug();
    return;
  }

  const int rows = g_grid_rows;
  const int cols = g_grid_cols;
  const int total = rows * cols;
  const bool size_ok =
      rows > 0 &&
      cols > 0 &&
      total > 0 &&
      static_cast<int>(Candidate_AP_vec_g.size()) == total &&
      static_cast<int>(Candidate_AP_i_raw_g.size()) == total &&
      static_cast<int>(Candidate_AP_wbad_g.size()) == total &&
      static_cast<int>(Candidate_AP_dynamic_reliability_weight_g.size()) == total &&
      static_cast<int>(Candidate_AP_active_g.size()) == total &&
      static_cast<int>(Candidate_AP_debug_state_g.size()) == total &&
      static_cast<int>(Candidate_AP_raw_score_g.size()) == total &&
      static_cast<int>(Candidate_AP_score_g.size()) == total &&
      static_cast<int>(Candidate_AP_good_region_score_g.size()) == total &&
      static_cast<int>(Candidate_AP_wstatic_g.size()) == total &&
      static_cast<int>(Candidate_AP_escape_score_g.size()) == total;
  if (!size_ok) {
    fill_zero_boundary_debug();
    return;
  }

  Candidate_AP_reliability_boundary_bonus_g.assign(total, 0.0f);
  Candidate_AP_reliability_boundary_gate_g.assign(total, 0.0f);
  Candidate_AP_reliability_motion_gate_g.assign(total, 0.0f);
  Candidate_AP_theta_motion_deg_g.assign(total, 180.0f);

  float i_ref = 0.0f;
  for (int id = 0; id < total; ++id) {
    if (!candidatePassesFilteredGridForBoundary_(id)) continue;
    const float i_raw = Candidate_AP_i_raw_g[id];
    if (std::isfinite(i_raw) && i_raw > i_ref) {
      i_ref = i_raw;
    }
  }
  if (i_ref <= 1e-6f) {
    return;
  }

  Eigen::Vector3d motion_dir = Body_dir_avg;
  if (!normalize_xy_dir_(&motion_dir)) {
    return;
  }

  std::vector<uint8_t> red_cells(total, 0);
  std::vector<uint8_t> green_cells(total, 0);
  for (int id = 0; id < total; ++id) {
    if (!candidatePassesFilteredGridForBoundary_(id)) continue;
    const float w_rel =
        std::isfinite(Candidate_AP_dynamic_reliability_weight_g[id])
            ? Candidate_AP_dynamic_reliability_weight_g[id]
            : 1.0f;
    if (w_rel <=
        g_dynamic_reliability_params.reliability_boundary_red_threshold) {
      red_cells[id] = 1;
      ++g_reliability_boundary_exploration_frame_stats.red_candidates;
    }
    if (w_rel >=
        g_dynamic_reliability_params.reliability_boundary_green_threshold) {
      green_cells[id] = 1;
    }
  }

  const float cap =
      std::max(
          0.0f,
          g_dynamic_reliability_params
              .reliability_boundary_exploration_cap_ratio) *
      i_ref;

  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < cols; ++col) {
      const int id = idx2d(row, col);
      if (!candidatePassesFilteredGridForBoundary_(id)) continue;

      const Eigen::Vector3d look_dir =
          Candidate_AP_vec_g[id] - current_position_;
      const float theta_motion_deg = angleDegXY_(look_dir, motion_dir);
      const float g_motion = motionAlignmentGate_(theta_motion_deg);
      Candidate_AP_theta_motion_deg_g[id] = theta_motion_deg;
      Candidate_AP_reliability_motion_gate_g[id] = g_motion;

      if (red_cells[id] != 0 || green_cells[id] == 0) continue;

      const float g_boundary =
          reliabilityBoundaryGate_(row, col, red_cells);
      if (g_boundary <= 0.0f) continue;

      Candidate_AP_reliability_boundary_gate_g[id] = g_boundary;
      ++g_reliability_boundary_exploration_frame_stats
            .green_boundary_candidates;

      if (g_motion <= 0.0f) continue;

      const float unclamped_bonus =
          g_dynamic_reliability_params
              .reliability_boundary_exploration_gain *
          i_ref *
          g_boundary *
          g_motion;
      const float e_boundary = std::min(unclamped_bonus, cap);
      if (e_boundary <= 0.0f) continue;

      Candidate_AP_reliability_boundary_bonus_g[id] = e_boundary;
      g_reliability_boundary_exploration_frame_stats.max_boundary_bonus =
          std::max(
              g_reliability_boundary_exploration_frame_stats
                  .max_boundary_bonus,
              e_boundary);

      if (dynamicEscapeModeActive_()) {
        const float w_static =
            std::isfinite(Candidate_AP_wstatic_g[id])
                ? Candidate_AP_wstatic_g[id]
                : 1.0f;
        const float e_boundary_norm =
            std::log1p(std::max(0.0f, e_boundary));
        Candidate_AP_raw_score_g[id] +=
            g_dynamic_escape_params.boundary_weight *
            e_boundary_norm *
            w_static;
      } else {
        const float i_aug = Candidate_AP_i_raw_g[id] + e_boundary;
        const float w_rel =
            std::isfinite(Candidate_AP_dynamic_reliability_weight_g[id])
                ? Candidate_AP_dynamic_reliability_weight_g[id]
                : 1.0f;
        Candidate_AP_raw_score_g[id] = i_aug * w_rel;
      }
      Candidate_AP_good_region_score_g[id] = Candidate_AP_raw_score_g[id];
    }
  }

  std::vector<float> row_max(rows, 0.0f);
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < cols; ++col) {
      const int id = idx2d(row, col);
      if (!candidatePassesFilteredGridForBoundary_(id)) continue;
      const float s = Candidate_AP_raw_score_g[id];
      if (std::isfinite(s) && s > row_max[row]) {
        row_max[row] = s;
      }
    }
  }

  Eigen::Vector3d vhat = Body_dir_avg;
  vhat.z() = 0.0;
  const double vnorm = vhat.norm();
  const bool have_dir = (vnorm > 1e-3);
  if (have_dir) vhat /= vnorm;

  for (int row = 0; row < rows; ++row) {
    int best_row_id = -1;
    float best_row_utility = -1e9f;
    for (int col = 0; col < cols; ++col) {
      const int id = idx2d(row, col);
      if (!candidatePassesFilteredGridForBoundary_(id)) {
        Candidate_AP_score_g[id] = -1e9f;
        continue;
      }

      const Eigen::Vector3d& p = Candidate_AP_vec_g[id];
      const float s = Candidate_AP_raw_score_g[id];
      float p_dir_normal = 1.0f;
      if (have_dir) {
        Eigen::Vector3d d = p - current_position_;
        d.z() = 0.0;
        const double dn = d.norm();
        if (dn > 1e-3) {
          const float cosang =
              clampf(
                  static_cast<float>((d / dn).dot(vhat)),
                  -1.0f,
                  1.0f);
          const float s_hat =
              (row_max[row] > 1e-6f)
                  ? (s / (row_max[row] + 1e-6f))
                  : 0.0f;
          p_dir_normal =
              score_aware_direction_multiplier_(
                  cosang, g_back_strength, s_hat);
        }
      }

      const float p_look_normal = look_direction_linear_multiplier_(p);
      float p_dir = p_dir_normal;
      float p_look = p_look_normal;
      relaxDynamicEscapePenalties_(
          p_dir_normal,
          p_look_normal,
          &p_dir,
          &p_look);
      const float utility = s * p_dir * p_look;
      Candidate_AP_score_g[id] = utility;
      if (utility > best_row_utility) {
        best_row_utility = utility;
        best_row_id = id;
      }
    }

    const int sample_idx = Anchor_index + row;
    if (best_row_id >= 0 &&
        sample_idx >= 0 &&
        sample_idx < static_cast<int>(Sample_points.size())) {
      Sample_points[sample_idx] = Candidate_AP_vec_g[best_row_id];
    }
  }
}

static void logReliabilityBoundaryExplorationSummary_(int best_i)
{
  (void)best_i;
}

// helper: convert Eigen -> geometry_msgs::Point
static inline geometry_msgs::Point toMsgPoint(const Eigen::Vector3d& v) {
  geometry_msgs::Point p;
  p.x = v.x(); p.y = v.y(); p.z = v.z();
  return p;
}

static Node wbadSurfaceVoxelFromPoint_(const Eigen::Vector3d& p,
                                       double resolution)
{
  auto coord_to_index = [resolution](double v) -> int {
    if (v > 0.0) {
      return static_cast<int>(std::floor((v + resolution) / resolution));
    }
    return static_cast<int>(std::floor(v / resolution));
  };

  return Node(coord_to_index(p.x()),
              coord_to_index(p.y()),
              coord_to_index(p.z()));
}

static bool getCachedWBadSurfaceGate_(const Eigen::Vector3d& hit_point,
                                      double resolution,
                                      float* gate_out)
{
  if (!gate_out || !g_wbad_surface_gate_cache_enabled || resolution <= 0.0 ||
      !std::isfinite(hit_point.x()) || !std::isfinite(hit_point.y()) ||
      !std::isfinite(hit_point.z())) {
    return false;
  }

  const Node voxel = wbadSurfaceVoxelFromPoint_(hit_point, resolution);
  const ros::Time now = ros::Time::now();

  std::lock_guard<std::mutex> lock(g_wbad_surface_gate_cache_mutex);
  auto it = g_wbad_surface_gate_cache.find(voxel);
  if (it == g_wbad_surface_gate_cache.end()) {
    return false;
  }

  const double age_s = (now - it->second.stamp).toSec();
  if (age_s <= g_wbad_surface_gate_cache_timeout_s) {
    *gate_out = it->second.gate;
    return true;
  }

  g_wbad_surface_gate_cache.erase(it);
  return false;
}

static void setCachedWBadSurfaceGate_(const Eigen::Vector3d& hit_point,
                                      double resolution,
                                      float gate)
{
  if (!g_wbad_surface_gate_cache_enabled || resolution <= 0.0 ||
      !std::isfinite(hit_point.x()) || !std::isfinite(hit_point.y()) ||
      !std::isfinite(hit_point.z())) {
    return;
  }

  const Node voxel = wbadSurfaceVoxelFromPoint_(hit_point, resolution);
  WBadSurfaceGateCacheCell cell;
  cell.gate = gate;
  cell.stamp = ros::Time::now();

  std::lock_guard<std::mutex> lock(g_wbad_surface_gate_cache_mutex);
  g_wbad_surface_gate_cache[voxel] = cell;
}

static void pruneWBadSurfaceGateCacheIfNeeded_()
{
  if (!g_wbad_surface_gate_cache_enabled) {
    return;
  }

  const size_t max_cells =
      static_cast<size_t>(std::max(100, g_wbad_surface_gate_cache_max_cells));

  std::lock_guard<std::mutex> lock(g_wbad_surface_gate_cache_mutex);
  if (g_wbad_surface_gate_cache.size() <= max_cells) {
    return;
  }

  const ros::Time now = ros::Time::now();
  for (auto it = g_wbad_surface_gate_cache.begin();
       it != g_wbad_surface_gate_cache.end();)
  {
    const double age_s = (now - it->second.stamp).toSec();
    if (age_s > g_wbad_surface_gate_cache_timeout_s) {
      it = g_wbad_surface_gate_cache.erase(it);
    } else {
      ++it;
    }
  }

  if (g_wbad_surface_gate_cache.size() > max_cells) {
    g_wbad_surface_gate_cache.clear();
  }
}

static bool estimate_esdf_surface_normal_at_point_(const Eigen::Vector3d& p,
                                                   Eigen::Vector3d* normal_out)
{
  if (!normal_out || !g_esdf_backend) return false;

  auto sample_signed_distance = [](const Eigen::Vector3d& q,
                                   float* dist_out) -> bool {
    if (!dist_out || !g_esdf_backend) return false;
    return g_esdf_backend->querySignedDistance(toMsgPoint(q), dist_out);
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

static bool refine_surface_point_along_view_ray_(const Eigen::Vector3d& candidate,
                                                 Eigen::Vector3d* surface_point_out)
{
  if (!surface_point_out || !g_esdf_backend) return false;

  Eigen::Vector3d to_cam = current_position_ - candidate;
  const double ray_len = to_cam.norm();
  if (ray_len < 1e-4) return false;
  to_cam /= ray_len;

  auto sample_signed_distance = [](const Eigen::Vector3d& q, float* dist_out) -> bool {
    if (!dist_out || !g_esdf_backend) return false;
    return g_esdf_backend->querySignedDistance(toMsgPoint(q), dist_out);
  };

  const float max_search_m = std::min(1.2f, static_cast<float>(ray_len));
  const float step_m = 0.05f;

  bool have_any = false;
  bool have_prev = false;
  float best_abs = 1e9f;
  float prev_sd = 0.0f;
  Eigen::Vector3d prev_q = candidate;
  Eigen::Vector3d best_q = candidate;

  for (float s = 0.0f; s <= max_search_m + 1e-4f; s += step_m) {
    const Eigen::Vector3d q = candidate + (double)s * to_cam;
    float sd = 0.0f;
    if (!sample_signed_distance(q, &sd)) continue;

    const float abs_sd = std::fabs(sd);
    if (!have_any || abs_sd < best_abs) {
      best_abs = abs_sd;
      best_q = q;
      have_any = true;
    }

    if (have_prev) {
      const bool sign_change = ((prev_sd <= 0.0f && sd >= 0.0f) ||
                                (prev_sd >= 0.0f && sd <= 0.0f));
      if (sign_change) {
        const float denom = std::fabs(prev_sd) + std::fabs(sd);
        const float t = (denom > 1e-5f) ? (std::fabs(prev_sd) / denom) : 0.5f;
        *surface_point_out = prev_q + (double)t * (q - prev_q);
        return true;
      }
    }

    prev_sd = sd;
    prev_q = q;
    have_prev = true;
  }

  if (!have_any) return false;
  *surface_point_out = best_q;
  return true;
}

static inline float surface_view_gate_from_surface_point_(const Eigen::Vector3d& surface_point,
                                                          float d_cam)
{
  if (!g_esdf_backend) return 1.0f;

  Eigen::Vector3d view_ray = surface_point - current_position_;
  const double ray_norm = view_ray.norm();
  if (ray_norm < 1e-4) return 1.0f;
  view_ray /= ray_norm;

  Eigen::Vector3d normal;
  if (!estimate_esdf_surface_normal_at_point_(surface_point, &normal)) {
    return 1.0f;
  }

  const float sin_plane_angle =
      clampf(std::fabs((float)view_ray.dot(normal)), 0.0f, 1.0f);
  const float plane_angle = std::asin(sin_plane_angle);
  const float d_min = minimum_surface_view_distance_m_();
  const float alpha_max = alpha_max_from_distance_(d_cam);

  if (d_cam < d_min) return 0.0f;
  if (plane_angle > alpha_max) return 0.0f;
  return 1.0f;
}

static inline float occupied_surface_view_gate_(const Eigen::Vector3d& candidate,
                                                float d_cam)
{
  if (!g_esdf_backend) return 1.0f;

  Eigen::Vector3d surface_point = candidate;
  if (!refine_surface_point_along_view_ray_(candidate, &surface_point)) {
    return 1.0f;
  }

  const float surface_d_cam =
      std::max(1e-4f, static_cast<float>((surface_point - current_position_).norm()));
  return surface_view_gate_from_surface_point_(surface_point,
                                               (surface_d_cam > 1e-4f) ? surface_d_cam : d_cam);
}

static bool find_first_surface_hit_on_ray_(const Eigen::Vector3d& ray_end,
                                           Eigen::Vector3d* surface_point_out,
                                           float* surface_dist_out)
{
  if (!surface_point_out || !g_esdf_backend) return false;

  const Eigen::Vector3d ray = ray_end - current_position_;
  const double ray_len = ray.norm();
  if (ray_len < 1e-4) return false;

  const Eigen::Vector3d ray_dir = ray / ray_len;
  const float base_step = std::max(0.03f, g_safety_params_local.ray_step_m);
  const float max_step = std::max(0.03f, 0.5f * static_cast<float>(Octomap_Resolution_));
  const float step = std::min(base_step, max_step);
  const int N = std::max(1, static_cast<int>(std::ceil(ray_len / step)));

  for (int i = 1; i <= N; ++i)
  {
    const double s = std::min(ray_len, step * static_cast<double>(i));
    const Eigen::Vector3d q = current_position_ + s * ray_dir;
    const safety::Result r = g_esdf_backend->query(toMsgPoint(q));
    if (r.state != safety::State::OCCUPIED) continue;

    *surface_point_out = q;
    if (surface_dist_out) {
      *surface_dist_out = static_cast<float>((q - current_position_).norm());
    }
    return true;
  }

  return false;
}

static bool find_first_surface_hit_on_ray_adaptive_(
    const Eigen::Vector3d& origin,
    const Eigen::Vector3d& dir_unit,
    float ray_len,
    Eigen::Vector3d* hit_point,
    float* hit_dist)
{
  if (!g_esdf_backend || ray_len <= 1e-4f) return false;

  const double dir_norm = dir_unit.norm();
  if (dir_norm < 1e-4) return false;

  const Eigen::Vector3d dir = dir_unit / dir_norm;
  float s = 0.0f;

  while (s <= ray_len)
  {
    const Eigen::Vector3d q = origin + static_cast<double>(s) * dir;
    const safety::Result r = g_esdf_backend->query(toMsgPoint(q));

    if (r.state == safety::State::OCCUPIED)
    {
      if (hit_point) *hit_point = q;
      if (hit_dist) *hit_dist = s;
      return true;
    }

    float step = g_wbad_ray_step_min_m;
    if (r.state == safety::State::FREE && std::isfinite(r.clearance_m))
    {
      step = g_wbad_clearance_step_scale * r.clearance_m;
      step = std::max(g_wbad_ray_step_min_m,
                      std::min(g_wbad_ray_step_max_m, step));
    }
    else
    {
      step = g_wbad_ray_step_max_m;
    }

    if (!std::isfinite(step) || step <= 0.0f)
    {
      step = g_wbad_ray_step_min_m;
    }

    s += step;
  }

  return false;
}

static bool isOccludedRay_ESDF(const Eigen::Vector3d& from,
                               const Eigen::Vector3d& to,
                               const bool allow_end_occupied)
{
  if (!g_esdf_backend) return false;

  const Eigen::Vector3d d = to - from;
  const double len = d.norm();
  if (len < 1e-3) return false;

  const float step = std::max(1e-3f, g_safety_params_local.ray_step_m);
  const int N = std::max(2, (int)std::floor(len / step));

  const float end_margin = std::max(0.0f, g_safety_params_local.ray_end_margin_m);

  // sample *ενδιάμεσα* (όχι endpoints)
  for (int i = 1; i < N; ++i)
  {
    const double t = (double)i / (double)N;
    const Eigen::Vector3d p = from + t * d;

    const float s = static_cast<float>(t * len);
    const bool near_end = (s >= static_cast<float>(len) - end_margin);

    const safety::Result r = g_esdf_backend->query(toMsgPoint(p));

    // OCCUPIED on ray => occluded, EXCEPT: allow near end if endpoint is OCCUPIED target
    if (r.state == safety::State::OCCUPIED) {
      if (near_end && allow_end_occupied) {
        continue;  // θεωρούμε ότι είναι το ίδιο το target surface
      }
      return true;  // occluder πριν το endpoint
    }

    // OPTIONAL: UNKNOWN on ray blocks visibility (ανάλογα με το param σου)
    if (g_safety_params_local.ray_unknown_as_hit &&
        r.state == safety::State::UNKNOWN) {
      return true;
    }

    // NOTE: αφαιρέσαμε το "FREE but low-clearance => hit" (το hit που είπες να φύγει)
  }

  return false;
}

static bool wbadRayDebugArraysConsistent_()
{
  const size_t n = WBad_ray_end_pts_g.size();
  return n > 0 &&
         WBad_ray_hit_pts_g.size() == n &&
         WBad_ray_hit_dist_g.size() == n &&
         WBad_ray_gate_g.size() == n &&
         WBad_ray_has_hit_g.size() == n;
}

static bool isCandidateOccludedByWBad_(
    const Eigen::Vector3d& current_position,
    const Eigen::Vector3d& candidate_position)
{
  if (!wbadRayDebugArraysConsistent_()) {
    return false;
  }

  const Eigen::Vector3d d = candidate_position - current_position;
  if (!std::isfinite(d.x()) || !std::isfinite(d.y()) || !std::isfinite(d.z())) {
    return false;
  }

  const float candidate_dist = static_cast<float>(d.norm());
  const double xy_norm = d.head<2>().norm();
  if (!std::isfinite(candidate_dist) || candidate_dist < 1e-4f ||
      !std::isfinite(xy_norm) || xy_norm < 1e-4) {
    return false;
  }

  const int ray_count = static_cast<int>(WBad_ray_hit_dist_g.size());
  const int center_bin = angleToWBadBin_(std::atan2(d.y(), d.x()), ray_count);
  const int radius =
      g_wbad_candidate_occlusion_use_neighbor_bins
          ? g_wbad_candidate_occlusion_neighbor_radius_bins
          : 0;

  for (int offset = -radius; offset <= radius; ++offset) {
    const int bin = wrapWBadBin_(center_bin + offset, ray_count);
    if (bin < 0 || bin >= ray_count) {
      continue;
    }
    if (WBad_ray_has_hit_g[bin] == 0) {
      continue;
    }

    const float hit_dist = WBad_ray_hit_dist_g[bin];
    if (!std::isfinite(hit_dist)) {
      continue;
    }
    if (hit_dist < candidate_dist - g_wbad_candidate_occlusion_margin_m) {
      return true;
    }
  }

  return false;
}

static bool candidateOcclusionExact_(
    const Eigen::Vector3d& p,
    safety::State state)
{
  ++g_candidate_occlusion_frame_stats.exact_calls;
  const bool allow_end_occupied = (state == safety::State::OCCUPIED);
  const bool occluded =
      isOccludedRay_ESDF(current_position_, p, allow_end_occupied);
  if (occluded) {
    ++g_candidate_occlusion_frame_stats.exact_rejected;
  }
  return occluded;
}

static bool candidateOcclusionWBadOrFallback_(
    const Eigen::Vector3d& p,
    safety::State state)
{
  ++g_candidate_occlusion_frame_stats.wbad_calls;

  if (wbadRayDebugArraysConsistent_()) {
    const bool occluded = isCandidateOccludedByWBad_(current_position_, p);
    if (occluded) {
      ++g_candidate_occlusion_frame_stats.wbad_rejected;
    }
    return occluded;
  }

  ROS_WARN_THROTTLE(
      1.0,
      "[view_planner] WBad candidate occlusion requested but WBad ray arrays "
      "are unavailable/inconsistent; falling back to exact occlusion when possible");
  if (g_esdf_backend) {
    return candidateOcclusionExact_(p, state);
  }
  return false;
}

static bool candidateOcclusionByMode_(
    const Eigen::Vector3d& p,
    safety::State state)
{
  ++g_candidate_occlusion_frame_stats.total;
  switch (g_candidate_occlusion_mode) {
    case CandidateOcclusionMode::EXACT:
      return candidateOcclusionExact_(p, state);
    case CandidateOcclusionMode::WBAD_GATE:
      return candidateOcclusionWBadOrFallback_(p, state);
    case CandidateOcclusionMode::OFF:
      ++g_candidate_occlusion_frame_stats.off_calls;
      return false;
  }
  return false;
}

static void compareCandidateOcclusionIfNeeded_(
    const Eigen::Vector3d& p,
    safety::State state,
    bool output_occluded)
{
  if (!g_compare_wbad_gate_to_exact_occlusion ||
      g_candidate_occlusion_frame_stats.compare_checked >=
          g_compare_wbad_gate_to_exact_max_candidates ||
      !g_esdf_backend) {
    return;
  }

  const bool exact = candidateOcclusionExact_(p, state);
  bool wbad = false;
  if (wbadRayDebugArraysConsistent_()) {
    wbad = isCandidateOccludedByWBad_(current_position_, p);
  }

  (void)output_occluded;
  ++g_candidate_occlusion_frame_stats.compare_checked;
  if (exact == wbad) {
    ++g_candidate_occlusion_frame_stats.compare_agree;
  } else if (exact && !wbad) {
    ++g_candidate_occlusion_frame_stats.compare_exact_only_occluded;
  } else if (!exact && wbad) {
    ++g_candidate_occlusion_frame_stats.compare_wbad_only_occluded;
  }
}

static float candidateWBadGateForPoint_(const Eigen::Vector3d& p,
                                        safety::State state,
                                        float d_cam)
{
  if (state == safety::State::OCCUPIED) {
    return occupied_surface_view_gate_(p, d_cam);
  }

  if (!wbadRayDebugArraysConsistent_()) {
    return 1.0f;
  }

  Eigen::Vector3d d = p - current_position_;
  d.z() = 0.0;
  if (!std::isfinite(d.x()) || !std::isfinite(d.y()) ||
      d.head<2>().norm() < 1e-4) {
    return 1.0f;
  }

  const int ray_count = static_cast<int>(WBad_ray_gate_g.size());
  if (ray_count <= 0) {
    return 1.0f;
  }

  const int ray_idx = angleToWBadBin_(std::atan2(d.y(), d.x()), ray_count);
  if (ray_idx < 0 || ray_idx >= ray_count) {
    return 1.0f;
  }
  return std::isfinite(WBad_ray_gate_g[ray_idx])
             ? clampf(WBad_ray_gate_g[ray_idx], 0.0f, 1.0f)
             : 1.0f;
}

// local
const int Anchor_size = 20; // 优化的锚点的个数
float Anchor_step_size = 0.4;
double Trajector_Grow_Start = -1.8; //
Eigen::Vector3d Anchor_init(Trajector_Grow_Start, -0.0, 0.4);
double Horizon_search_range = 10; // 8×Octomap_Resolution_的距离

Eigen::Vector3d best_view_point_;

double second_sum = 0;
int second_count = 0;

void Init_Anchor_points()
{
  Eigen::Vector3d p_tm = Anchor_init;
  for (int i = 0; i < Anchor_size; ++i)
  {
    p_tm.x() = Anchor_init.x() + i * Anchor_step_size;
    Anchor_points.push_back(p_tm);
  }
}

void Init_Sample_points()
{
  Eigen::Vector3d p_tm = Anchor_init;
  for (int i = 0; i < Anchor_size; ++i)
  {
    p_tm.x() = Anchor_init.x() + i * Anchor_step_size;
    Sample_points.push_back(p_tm);
  }
}

void igo_view_planner(octomap::OcTree *map_tree)
{
  maptree_igo_ = map_tree;
}

void Generate_TP_()
{
  Anchor_points.clear();

  // Fixed lateral axis captured once when the planner starts.
  const Eigen::Vector3d& grid_y = g_grid_lateral_axis;

  // ✅ make anchors symmetric around drone (centered)
  const double start = -0.5 * (Anchor_size - 1) * Anchor_step_size;

  for (int i = 0; i < Anchor_size; ++i)
  {
    const double off = start + i * Anchor_step_size;
    Anchor_points.push_back(current_position_ + grid_y * off);
  }
}

void Rectangle_Sampling(
    const Eigen::Vector3d& AP_ref,
    int row_id,
    std::vector<float>& Candidate_AP_density,
    std::vector<float>& Candidate_AP_index,
    std::vector<bool>* out_occluded_flags,
    bool /*apply_column_mask*/,
    bool record_globals)
{
  Candidate_AP_density.clear();
  Candidate_AP_index.clear();

  // θ values for this row (same indexing as Candidate_AP_density)
  g_theta_row.clear();
  g_theta_row.reserve((int)(2 * Horizon_search_range + 1));

  const int N = (int)(2 * Horizon_search_range + 1);

  // emergency: if camera is inside occupied -> treat all as occluded
  bool camera_in_collision = false;
  if (g_esdf_backend) {
    const safety::Result cam = g_esdf_backend->query(toMsgPoint(current_position_));
    camera_in_collision = (cam.state == safety::State::OCCUPIED);
  }

  // local caches (per row)
  std::vector<Eigen::Vector3d> cand_pos;
  std::vector<float>           cand_i_raw;
  std::vector<safety::State>   cand_state;
  std::vector<bool>            cand_occluded;
  std::vector<float>           cand_dcam;
  std::vector<float>           cand_wcam;
  std::vector<float>           cand_wbad;
  std::vector<uint8_t>         cand_wbad_pruned;
  std::vector<uint8_t>         cand_active;

  cand_pos.reserve(N);
  cand_i_raw.reserve(N);
  cand_state.reserve(N);
  cand_occluded.reserve(N);
  cand_dcam.reserve(N);
  cand_wcam.reserve(N);
  cand_wbad.reserve(N);
  cand_wbad_pruned.reserve(N);
  cand_active.reserve(N);

  // -------------------------
  // Pass #1: build candidates + query state + ray occlusion
  // -------------------------
  // Escape mode keeps this fixed grid intact. Object-centric lateral samples are
  // appended after the grid and boundary pass, then final selection considers
  // the combined candidate vector.
  int idx = 0;
  for (int i = -(int)Horizon_search_range; i <= (int)Horizon_search_range; ++i, ++idx)
  {
    const Eigen::Vector3d p =
        AP_ref + Dir_search * (static_cast<double>(i) * Octomap_Resolution_);

    const float d_cam = (float)(p - current_position_).norm();
    float w_cam = 0.0f;
    bool active = false;
    {
      w_cam = w_cam_smooth(d_cam);
      active = candidatePassesWCamPruning_(w_cam);
    }

    cand_pos.push_back(p);
    if (record_globals) Candidate_AP_vec_g.push_back(p);

    safety::Result sres;
    if (active && g_esdf_backend) {
      sres = g_esdf_backend->query(toMsgPoint(p));
    } else {
      sres = safety::Result{ safety::State::UNKNOWN, 0.0f };
    }

    cand_state.push_back(sres.state);
    if (record_globals) Candidate_AP_state_g.push_back(sres.state);

    bool occluded = false;
    if (!active) {
      occluded = true;
    } else if (camera_in_collision) {
      occluded = true;
    } else {
      occluded = candidateOcclusionByMode_(p, sres.state);
      compareCandidateOcclusionIfNeeded_(p, sres.state, occluded);
    }
    cand_occluded.push_back(occluded);

    cand_dcam.push_back(d_cam);
    cand_wcam.push_back(w_cam);
    cand_wbad.push_back(1.0f);
    cand_wbad_pruned.push_back(0);
    cand_active.push_back(active ? 1 : 0);
  }

  if (out_occluded_flags) *out_occluded_flags = cand_occluded;

  // -------------------------
  // Pass #1b: pull the full-grid w_bad gate that was precomputed once from an
  // ESDF ray fan around the drone. Each candidate inherits the gate of the
  // nearest independent ray, regardless of the candidate's own occupancy state.
  // -------------------------
  const bool have_wbad_grid =
      (g_grid_rows > 0) &&
      (g_grid_cols == N) &&
      ((int)g_wbad2d.size() == g_grid_rows * g_grid_cols);
  for (int idx = 0; idx < N; ++idx) {
    if (have_wbad_grid && row_id >= 0 && row_id < g_grid_rows) {
      cand_wbad[idx] = g_wbad2d[idx2d(row_id, idx)];
    } else if (cand_state[idx] == safety::State::OCCUPIED) {
      cand_wbad[idx] = occupied_surface_view_gate_(cand_pos[idx], cand_dcam[idx]);
    } else {
      cand_wbad[idx] = 1.0f;
    }
    if (!candidatePassesWBadPruning_(cand_wbad[idx])) {
      cand_active[idx] = 0;
      cand_wbad_pruned[idx] = 1;
    }
  }

  // ==========================
  // Direction (for theta only)
  // ==========================
  Eigen::Vector3d vhat = Body_dir_avg;
  vhat.z() = 0.0;
  const double vnorm = vhat.norm();
  const bool have_dir = (vnorm > 1e-3);
  if (have_dir) vhat /= vnorm;

  // -------------------------
  // Pass #2a: compute the raw row score S_i and the row maximum S_row_max.
  // -------------------------
  std::vector<float> cand_raw_score(N, 0.0f);
  std::vector<float> cand_dynamic_risk(N, 0.0f);
  std::vector<float> cand_static_confidence(N, 1.0f);
  std::vector<float> cand_wdyn(N, 1.0f);
  std::vector<float> cand_wstatic(N, 1.0f);
  std::vector<float> cand_escape_score(N, 0.0f);
  std::vector<float> cand_escape_clearance_gate(N, 0.0f);
  std::vector<float> cand_escape_lateral_gate(N, 0.0f);
  std::vector<int> cand_escape_side(N, 0);
  std::vector<float> cand_reveal_score(N, 0.0f);
  float S_row_max = 0.0f;

  {
    for (int idx = 0; idx < N; ++idx)
    {
      const Eigen::Vector3d& p = cand_pos[idx];
      if (cand_active[idx] == 0) {
        cand_i_raw.push_back(0.0f);
        cand_raw_score[idx] = -1e9f;
        continue;
      }

      const bool occluded      = cand_occluded[idx];
      const bool bad_hard      = (camera_in_collision || occluded);
      float I_raw = 0.0f;
      float S_i = 0.0f;
      if (!bad_hard) {
        I_raw = Get_Neighbor_Info(p);
        DynamicReliabilityWeights reliability;
        {
          reliability = computeDynamicReliabilityWeights(p);
        }
        cand_dynamic_risk[idx] = reliability.dynamic_risk;
        cand_static_confidence[idx] = reliability.static_confidence;
        cand_wdyn[idx] = reliability.w_dyn;
        cand_wstatic[idx] = reliability.w_static;
        recordDynamicReliabilityStats_(reliability);
        // W_cam and WBad have already filtered the candidate grid. The score
        // keeps information gain and reliability terms only.
        // U_base(q) = IG(q) * W_dyn(q) * W_static(q).
        if (dynamicEscapeModeActive_()) {
          const float I_norm = std::log1p(std::max(0.0f, I_raw));
          const float E_escape =
              computeDynamicEscapeScore_(
                  p,
                  &cand_escape_clearance_gate[idx],
                  &cand_escape_lateral_gate[idx],
                  &cand_escape_side[idx]);
          cand_escape_score[idx] = E_escape;
          const float E_reveal =
              computeDynamicRevealScore_(
                  p,
                  cand_escape_clearance_gate[idx],
                  I_norm,
                  reliability.w_static);
          cand_reveal_score[idx] = E_reveal;

          const float info_part =
              g_dynamic_escape_params.info_gain_weight *
              I_norm *
              reliability.w_static;
          const float escape_part =
              g_dynamic_escape_params.escape_gain * E_escape;
          const float reveal_part =
              g_dynamic_escape_params.reveal_gain * E_reveal;

          // Dynamic risk activates escape mode; it must not suppress escape
          // candidates through W_dyn while this objective is active.
          S_i = escape_part + reveal_part + info_part;
        } else {
          S_i = I_raw * reliability.w_dyn * reliability.w_static;
        }
      } else {
        ++g_candidate_occlusion_frame_stats.info_gain_skipped;
      }
      cand_i_raw.push_back(I_raw);
      if (std::isfinite(I_raw)) {
        g_i_raw_now = I_raw;
        g_i_raw_min = std::min(g_i_raw_min, I_raw);
        g_i_raw_max = std::max(g_i_raw_max, I_raw);
      }

      cand_raw_score[idx] = S_i;
      if (S_i > S_row_max) S_row_max = S_i;
    }
  }

  // -------------------------
  // Pass #2b: compute the score-aware direction penalty and final utility.
  // -------------------------
  idx = 0;
  for (int i = -(int)Horizon_search_range; i <= (int)Horizon_search_range; ++i, ++idx)
  {
    const Eigen::Vector3d& p = cand_pos[idx];
    const safety::State st   = cand_state[idx];
    const bool occluded      = cand_occluded[idx];
    const bool active        = (cand_active[idx] != 0);

    const bool bad_hard = (camera_in_collision || occluded);
    const bool filtered = active && !bad_hard;
    const float w_cam = cand_wcam[idx];
    const float w_bad = cand_wbad[idx];
    const float S = cand_raw_score[idx];
    const float S_info = S;

    float theta = 0.0f;
    bool gate_front = false;
    float S_hat = 0.0f;
    float P_dir_normal = 1.0f;
    if (filtered && have_dir) {
      Eigen::Vector3d d = p - current_position_;
      d.z() = 0.0;
      const double dn = d.norm();
      const float s = (float)d.dot(vhat);
      gate_front = (s >= kFrontStatsS);
      if (dn > 1e-3) {
        const float cosang = clampf((float)((d / dn).dot(vhat)), -1.0f, 1.0f);
        theta = std::acos(cosang);  // diagnostics only
        S_hat = (S_row_max > 1e-6f) ? (S / (S_row_max + 1e-6f)) : 0.0f;
        P_dir_normal =
            score_aware_direction_multiplier_(cosang, g_back_strength, S_hat);
      }
    }
    g_theta_row.push_back(theta);

    // This is what polyfit sees from the filtered grid: raw score before the
    // direction/look multipliers for valid cells, rejected otherwise.
    Candidate_AP_density.push_back(filtered ? S : -1e9f);
    Candidate_AP_index.push_back((float)i);

    if (record_globals) {
      // debug label
      uint8_t dbg;
      if (!active) {
        dbg = (cand_wbad_pruned[idx] != 0) ? DBG_WBAD_PRUNED : DBG_WCAM_PRUNED;
      } else if (bad_hard) {
        dbg = (camera_in_collision || occluded) ? DBG_OCCLUDED : DBG_OCCUPIED_NEAR;
      } else {
        dbg = (st == safety::State::UNKNOWN) ? DBG_UNKNOWN : DBG_FREE_VALID;
      }
      Candidate_AP_debug_state_g.push_back(dbg);

      const float P_look_normal =
          filtered ? look_direction_linear_multiplier_(p) : 0.0f;
      float P_dir = P_dir_normal;
      float P_look = P_look_normal;
      relaxDynamicEscapePenalties_(
          P_dir_normal,
          P_look_normal,
          &P_dir,
          &P_look);
      // Direction/look penalties are applied only on the filtered candidate
      // grid, not over the full raw grid.
      const float utility = filtered ? (S * P_dir * P_look) : -1e9f;

      Candidate_AP_i_raw_g.push_back(std::isfinite(cand_i_raw[idx]) ? cand_i_raw[idx] : 0.0f);
      Candidate_AP_raw_score_g.push_back(filtered && std::isfinite(S) ? S : 0.0f);
      Candidate_AP_score_g.push_back(utility);
      Candidate_AP_good_region_score_g.push_back(filtered ? S_info : 0.0f);

      Candidate_AP_wbad_g.push_back(w_bad);
      Candidate_AP_dynamic_reliability_weight_g.push_back(
          (active && !bad_hard)
              ? std::max(0.0f, cand_wdyn[idx] * cand_wstatic[idx])
              : 0.0f);
      Candidate_AP_dynamic_risk_g.push_back(cand_dynamic_risk[idx]);
      Candidate_AP_static_confidence_g.push_back(cand_static_confidence[idx]);
      Candidate_AP_wdyn_g.push_back(cand_wdyn[idx]);
      Candidate_AP_wstatic_g.push_back(cand_wstatic[idx]);
      Candidate_AP_wcam_g.push_back(w_cam);
      Candidate_AP_active_g.push_back(active ? 1 : 0);
      Candidate_AP_gate_front_g.push_back(gate_front ? 1 : 0);
      Candidate_AP_escape_score_g.push_back(
          filtered ? cand_escape_score[idx] : 0.0f);
      Candidate_AP_escape_threat_g.push_back(
          dynamicEscapeModeActive_() ? g_dynamic_escape_context.threat : 0.0f);
      Candidate_AP_escape_clearance_gate_g.push_back(
          filtered ? cand_escape_clearance_gate[idx] : 0.0f);
      Candidate_AP_escape_lateral_gate_g.push_back(
          filtered ? cand_escape_lateral_gate[idx] : 0.0f);
      Candidate_AP_escape_side_g.push_back(filtered ? cand_escape_side[idx] : 0);
      Candidate_AP_reveal_score_g.push_back(
          filtered ? cand_reveal_score[idx] : 0.0f);
      Candidate_AP_is_escape_injected_g.push_back(0);
    }
  }

  // safety: ensure theta vector matches densities
  if (g_theta_row.size() != Candidate_AP_density.size()) {
    g_theta_row.resize(Candidate_AP_density.size(), 0.0f);
  }
}

void Adjust_AP_Body_polyfit(const Eigen::Vector3d &AP_ref, Eigen::Vector3d &AP_k, int index)
{
  std::vector<float> Candidate_AP_density;
  std::vector<float> Candidate_AP_index;

  // Rectangle_Sampling now fills:
  // - Candidate_AP_density[i] = S (raw score before the direction multiplier)
  // - g_theta_row[i] = theta for the same candidate
  Rectangle_Sampling(AP_ref,
                     /*row_id=*/index,
                     Candidate_AP_density,
                     Candidate_AP_index,
                     nullptr,
                     false,
                     true);

  float best_u = -1e9f;
  float best_index = 0.0f;

  Eigen::Vector3d vhat = Body_dir_avg;
  vhat.z() = 0.0;
  const double vnorm = vhat.norm();
  const bool have_dir = (vnorm > 1e-3);
  if (have_dir) vhat /= vnorm;

  float S_row_max = 0.0f;
  for (float S : Candidate_AP_density) {
    if (S > S_row_max) S_row_max = S;
  }

  const int M = (int)Candidate_AP_density.size();
  for (int i = 0; i < M; ++i)
  {
    const float S = Candidate_AP_density[i];  // raw score S
    if (!std::isfinite(S) || S <= -1e8f) {
      continue;
    }

    // rebuild candidate point p_i (same as sampling)
    const float idx_off = Candidate_AP_index[i];
    const Eigen::Vector3d p_i =
        AP_ref + Dir_search * (double)idx_off * Octomap_Resolution_;

    float P_dir_normal = 1.0f;
    if (have_dir) {
      Eigen::Vector3d d = p_i - current_position_;
      d.z() = 0.0;
      const double dn = d.norm();
      if (dn > 1e-3) {
        const float cosang = clampf((float)((d / dn).dot(vhat)), -1.0f, 1.0f);
        const float S_hat = (S_row_max > 1e-6f) ? (S / (S_row_max + 1e-6f)) : 0.0f;
        P_dir_normal =
            score_aware_direction_multiplier_(cosang, g_back_strength, S_hat);
      }
    }

    // Final utility over the filtered candidate grid:
    // U(q) = U_base(q) * P_dir(q) * P_look(q).
    const float P_look_normal = look_direction_linear_multiplier_(p_i);
    float P_dir = P_dir_normal;
    float P_look = P_look_normal;
    relaxDynamicEscapePenalties_(
        P_dir_normal,
        P_look_normal,
        &P_dir,
        &P_look);
    const float utility = S * P_dir * P_look;

    if (utility >= best_u) {
      best_u = utility;
      best_index = idx_off;
    }
  }

  AP_k = AP_ref + Dir_search * best_index * Octomap_Resolution_;
}

static void appendCandidateDebugRecord_(const Eigen::Vector3d& p,
                                        safety::State state,
                                        uint8_t dbg,
                                        bool active,
                                        bool gate_front,
                                        float i_raw,
                                        float raw_score,
                                        float utility,
                                        float w_bad,
                                        const DynamicReliabilityWeights& reliability,
                                        float w_cam,
                                        float escape_score,
                                        float escape_clearance_gate,
                                        float escape_lateral_gate,
                                        int escape_side,
                                        float reveal_score,
                                        bool is_escape_injected)
{
  Candidate_AP_vec_g.push_back(p);
  Candidate_AP_state_g.push_back(state);
  Candidate_AP_debug_state_g.push_back(dbg);

  Candidate_AP_i_raw_g.push_back(std::isfinite(i_raw) ? i_raw : 0.0f);
  Candidate_AP_raw_score_g.push_back(std::isfinite(raw_score) ? raw_score : 0.0f);
  Candidate_AP_score_g.push_back(std::isfinite(utility) ? utility : -1e9f);
  Candidate_AP_good_region_score_g.push_back(std::isfinite(raw_score) ? raw_score : 0.0f);

  Candidate_AP_wbad_g.push_back(std::isfinite(w_bad) ? w_bad : 0.0f);
  Candidate_AP_dynamic_reliability_weight_g.push_back(
      active ? std::max(0.0f, reliability.w_dyn * reliability.w_static) : 0.0f);
  Candidate_AP_dynamic_risk_g.push_back(reliability.dynamic_risk);
  Candidate_AP_static_confidence_g.push_back(reliability.static_confidence);
  Candidate_AP_wdyn_g.push_back(reliability.w_dyn);
  Candidate_AP_wstatic_g.push_back(reliability.w_static);
  Candidate_AP_wcam_g.push_back(std::isfinite(w_cam) ? w_cam : 0.0f);
  Candidate_AP_active_g.push_back(active ? 1 : 0);
  Candidate_AP_gate_front_g.push_back(gate_front ? 1 : 0);

  Candidate_AP_reliability_boundary_bonus_g.push_back(0.0f);
  Candidate_AP_reliability_boundary_gate_g.push_back(0.0f);
  Candidate_AP_reliability_motion_gate_g.push_back(0.0f);
  Candidate_AP_theta_motion_deg_g.push_back(180.0f);

  Candidate_AP_escape_score_g.push_back(
      std::isfinite(escape_score) ? escape_score : 0.0f);
  Candidate_AP_escape_threat_g.push_back(
      dynamicEscapeModeActive_() ? g_dynamic_escape_context.threat : 0.0f);
  Candidate_AP_escape_clearance_gate_g.push_back(
      std::isfinite(escape_clearance_gate) ? escape_clearance_gate : 0.0f);
  Candidate_AP_escape_lateral_gate_g.push_back(
      std::isfinite(escape_lateral_gate) ? escape_lateral_gate : 0.0f);
  Candidate_AP_escape_side_g.push_back(escape_side);
  Candidate_AP_reveal_score_g.push_back(
      std::isfinite(reveal_score) ? reveal_score : 0.0f);
  Candidate_AP_is_escape_injected_g.push_back(is_escape_injected ? 1 : 0);
}

static void scoreAndAppendEscapeInjectedCandidate_(const Eigen::Vector3d& p,
                                                   int expected_side,
                                                   bool camera_in_collision)
{
  if (!p.allFinite()) {
    ++g_dynamic_escape_injected_invalid_rejected_count;
    return;
  }

  Eigen::Vector3d baseline_v = p - current_position_;
  baseline_v.z() = 0.0;
  const float baseline_xy =
      static_cast<float>(baseline_v.head<2>().norm());
  const float d_cam = static_cast<float>((p - current_position_).norm());
  const float w_cam = w_cam_smooth(d_cam);
  const bool finite_distance = std::isfinite(d_cam);
  const bool movement_ok = baseline_xy >= 0.10f;
  const bool local_distance_ok =
      finite_distance &&
      d_cam <= std::max(0.5f, g_dynamic_escape_params.max_object_distance_m);
  const bool active =
      movement_ok &&
      local_distance_ok &&
      candidatePassesWCamPruning_(w_cam);
  if (!active) {
    ++g_dynamic_escape_injected_safety_wcam_rejected_count;
  }

  safety::Result sres;
  if (active && g_esdf_backend) {
    sres = g_esdf_backend->query(toMsgPoint(p));
  } else {
    sres = safety::Result{ safety::State::UNKNOWN, 0.0f };
  }

  bool occluded = false;
  const bool candidate_in_collision =
      active && (sres.state == safety::State::OCCUPIED);
  if (!active) {
    occluded = true;
  } else if (camera_in_collision) {
    occluded = true;
    ++g_dynamic_escape_injected_safety_wcam_rejected_count;
  } else if (candidate_in_collision) {
    ++g_dynamic_escape_injected_safety_wcam_rejected_count;
  } else {
    // Injected escape candidates are outside the fixed-grid WBad sampling
    // contract, so exact ray occlusion is authoritative for them.
    ++g_candidate_occlusion_frame_stats.total;
    occluded = candidateOcclusionExact_(p, sres.state);
    if (occluded) {
      ++g_dynamic_escape_injected_exact_rejected_count;
    }
  }

  const float w_bad = candidateWBadGateForPoint_(p, sres.state, d_cam);
  const bool wbad_ok = candidatePassesWBadPruning_(w_bad);
  const bool bad_hard = (camera_in_collision || candidate_in_collision || occluded);
  const bool filtered = active && wbad_ok && !bad_hard;

  DynamicReliabilityWeights reliability;
  float I_raw = 0.0f;
  float raw_score = 0.0f;
  float escape_score = 0.0f;
  float clearance_gate = 0.0f;
  float lateral_gate = 0.0f;
  int escape_side = expected_side;
  float reveal_score = 0.0f;

  if (filtered) {
    I_raw = Get_Neighbor_Info(p);
    {
      reliability = computeDynamicReliabilityWeights(p);
    }
    recordDynamicReliabilityStats_(reliability);

    escape_score =
        computeDynamicEscapeScore_(
            p, &clearance_gate, &lateral_gate, &escape_side);
    const float I_norm = std::log1p(std::max(0.0f, I_raw));
    reveal_score =
        computeDynamicRevealScore_(
            p,
            clearance_gate,
            I_norm,
            reliability.w_static);

    raw_score =
        g_dynamic_escape_params.escape_gain * escape_score +
        g_dynamic_escape_params.reveal_gain * reveal_score +
        g_dynamic_escape_params.info_gain_weight *
            I_norm *
            reliability.w_static;
  }

  Eigen::Vector3d vhat = Body_dir_avg;
  const bool have_dir = normalize_xy_dir_(&vhat);
  bool gate_front = false;
  float p_dir_normal = 1.0f;
  if (filtered && have_dir) {
    Eigen::Vector3d d = p - current_position_;
    d.z() = 0.0;
    const double dn = d.norm();
    gate_front = (static_cast<float>(d.dot(vhat)) >= kFrontStatsS);
    if (dn > 1e-3) {
      const float cosang =
          clampf(static_cast<float>((d / dn).dot(vhat)), -1.0f, 1.0f);
      p_dir_normal =
          score_aware_direction_multiplier_(
              cosang,
              g_back_strength,
              0.0f);
    }
  }

  const float p_look_normal =
      filtered ? look_direction_linear_multiplier_(p) : 0.0f;
  float p_dir = p_dir_normal;
  float p_look = p_look_normal;
  relaxDynamicEscapePenalties_(
      p_dir_normal,
      p_look_normal,
      &p_dir,
      &p_look);
  const float utility = filtered ? raw_score * p_dir * p_look : -1e9f;
  if (filtered && std::isfinite(utility)) {
    g_dynamic_escape_best_injected_score =
        std::max(g_dynamic_escape_best_injected_score, utility);
  }

  uint8_t dbg;
  if (!active) {
    dbg = DBG_WCAM_PRUNED;
  } else if (!wbad_ok) {
    dbg = DBG_WBAD_PRUNED;
  } else if (candidate_in_collision) {
    dbg = DBG_OCCUPIED_NEAR;
  } else if (bad_hard) {
    dbg = (camera_in_collision || occluded) ? DBG_OCCLUDED : DBG_OCCUPIED_NEAR;
  } else {
    dbg = (sres.state == safety::State::UNKNOWN) ? DBG_UNKNOWN : DBG_FREE_VALID;
  }

  appendCandidateDebugRecord_(
      p,
      sres.state,
      dbg,
      active && wbad_ok,
      gate_front,
      I_raw,
      filtered ? raw_score : 0.0f,
      utility,
      w_bad,
      reliability,
      w_cam,
      filtered ? escape_score : 0.0f,
      filtered ? clearance_gate : 0.0f,
      filtered ? lateral_gate : 0.0f,
      filtered ? escape_side : 0,
      filtered ? reveal_score : 0.0f,
      true);
}

static void AppendDynamicEscapeObjectCentricCandidates_()
{
  g_dynamic_escape_injected_candidate_count = 0;
  g_dynamic_escape_injected_exact_rejected_count = 0;
  g_dynamic_escape_injected_safety_wcam_rejected_count = 0;
  g_dynamic_escape_injected_invalid_rejected_count = 0;
  g_dynamic_escape_best_injected_score = -1e9f;
  if (!dynamicEscapeModeActive_() ||
      !g_dynamic_escape_params.enable_object_centric_candidates) {
    return;
  }

  const size_t base_count = Candidate_AP_vec_g.size();
  if (Candidate_AP_reliability_boundary_bonus_g.size() < base_count) {
    Candidate_AP_reliability_boundary_bonus_g.resize(base_count, 0.0f);
  }
  if (Candidate_AP_reliability_boundary_gate_g.size() < base_count) {
    Candidate_AP_reliability_boundary_gate_g.resize(base_count, 0.0f);
  }
  if (Candidate_AP_reliability_motion_gate_g.size() < base_count) {
    Candidate_AP_reliability_motion_gate_g.resize(base_count, 0.0f);
  }
  if (Candidate_AP_theta_motion_deg_g.size() < base_count) {
    Candidate_AP_theta_motion_deg_g.resize(base_count, 180.0f);
  }

  Eigen::Vector3d r =
      g_dynamic_escape_context.object_center_pred - current_position_;
  r.z() = 0.0;
  if (!normalize_xy_dir_(&r)) {
    return;
  }

  const Eigen::Vector3d left(-r.y(), r.x(), 0.0);
  const Eigen::Vector3d right = -left;

  bool camera_in_collision = false;
  if (g_esdf_backend) {
    const safety::Result cam =
        g_esdf_backend->query(toMsgPoint(current_position_));
    camera_in_collision = (cam.state == safety::State::OCCUPIED);
  }

  const double z_ref = current_position_.z();
  auto append_side = [&](const Eigen::Vector3d& side_dir, int side_label) {
    for (float lateral_offset : g_dynamic_escape_params.lateral_offsets) {
      if (!std::isfinite(lateral_offset) || lateral_offset <= 0.0f) continue;
      for (float forward_offset : g_dynamic_escape_params.forward_offsets) {
        if (!std::isfinite(forward_offset)) continue;
        Eigen::Vector3d q =
            current_position_ +
            static_cast<double>(lateral_offset) * side_dir +
            static_cast<double>(forward_offset) * r;
        q.z() = z_ref;
        if (!q.allFinite()) continue;
        scoreAndAppendEscapeInjectedCandidate_(
            q, side_label, camera_in_collision);
        ++g_dynamic_escape_injected_candidate_count;
      }
    }
  };

  append_side(left, 1);
  append_side(right, -1);

}

static void ApplyDynamicEscapeSideCommitment_()
{
  if (!dynamicEscapeModeActive_()) {
    return;
  }

  float best_left = 0.0f;
  float best_right = 0.0f;
  const int n =
      std::min(
          std::min(
              static_cast<int>(Candidate_AP_score_g.size()),
              static_cast<int>(Candidate_AP_escape_score_g.size())),
          std::min(
              static_cast<int>(Candidate_AP_escape_side_g.size()),
              static_cast<int>(Candidate_AP_active_g.size())));
  for (int i = 0; i < n; ++i) {
    if (Candidate_AP_active_g[i] == 0) {
      continue;
    }
    if (i < static_cast<int>(Candidate_AP_debug_state_g.size())) {
      const uint8_t dbg = Candidate_AP_debug_state_g[i];
      if (dbg == DBG_OCCLUDED ||
          dbg == DBG_WCAM_PRUNED ||
          dbg == DBG_WBAD_PRUNED ||
          dbg == DBG_OCCUPIED_NEAR) {
        continue;
      }
    }
    const float total_score = Candidate_AP_score_g[i];
    if (!std::isfinite(total_score) || total_score <= -1e8f) {
      continue;
    }
    const float escape_geometry_score =
        std::isfinite(Candidate_AP_escape_score_g[i])
            ? Candidate_AP_escape_score_g[i]
            : 0.0f;
    if (escape_geometry_score <= 1e-4f) {
      continue;
    }
    const int side = Candidate_AP_escape_side_g[i];
    if (side > 0) {
      best_left = std::max(best_left, total_score);
    } else if (side < 0) {
      best_right = std::max(best_right, total_score);
    }
  }

  g_dynamic_escape_context.best_left_score = best_left;
  g_dynamic_escape_context.best_right_score = best_right;

  const ros::Time now = ros::Time::now();
  const int previous_side = g_dynamic_escape_context.committed_side;
  int next_side = previous_side;

  auto choose_best_side = [&]() -> int {
    if (best_left <= 1e-6f && best_right <= 1e-6f) return 0;
    return (best_left >= best_right) ? 1 : -1;
  };

  if (next_side == 0) {
    next_side = choose_best_side();
    if (next_side != 0) {
      g_dynamic_escape_context.side_commit_until =
          now + ros::Duration(g_dynamic_escape_params.side_commit_time_s);
    }
  } else if (!g_dynamic_escape_context.side_commit_until.isZero() &&
             now < g_dynamic_escape_context.side_commit_until) {
    // Keep the committed side until the hold window expires.
  } else {
    const float current_score = (next_side > 0) ? best_left : best_right;
    const float opposite_score = (next_side > 0) ? best_right : best_left;
    const int opposite_side = -next_side;
    if (opposite_score >
        std::max(1e-6f, current_score) *
            g_dynamic_escape_params.side_switch_ratio) {
      next_side = opposite_side;
      g_dynamic_escape_context.side_commit_until =
          now + ros::Duration(g_dynamic_escape_params.side_commit_time_s);
    }
  }

  g_dynamic_escape_context.committed_side = next_side;

  (void)previous_side;

  if (next_side == 0) {
    return;
  }

  const float wrong_side_penalty =
      clampf(g_dynamic_escape_params.wrong_side_penalty, 0.0f, 1.0f);
  const int m =
      std::min(
          static_cast<int>(Candidate_AP_score_g.size()),
          static_cast<int>(Candidate_AP_escape_side_g.size()));
  for (int i = 0; i < m; ++i) {
    const int side = Candidate_AP_escape_side_g[i];
    if (side == 0 || side == next_side) {
      continue;
    }
    if (!std::isfinite(Candidate_AP_score_g[i]) ||
        Candidate_AP_score_g[i] <= -1e8f) {
      continue;
    }
    Candidate_AP_score_g[i] *= wrong_side_penalty;
  }
}

static void assertCandidateDebugVectorsAligned_()
{
  const size_t n = Candidate_AP_vec_g.size();
  std::string mismatches;
  auto check = [&](const char* name, size_t size) {
    if (size == n) {
      return;
    }
    if (!mismatches.empty()) {
      mismatches += ", ";
    }
    mismatches += name;
    mismatches += "=";
    mismatches += std::to_string(size);
  };

  check("Candidate_AP_state_g", Candidate_AP_state_g.size());
  check("Candidate_AP_score_g", Candidate_AP_score_g.size());
  check("Candidate_AP_raw_score_g", Candidate_AP_raw_score_g.size());
  check("Candidate_AP_i_raw_g", Candidate_AP_i_raw_g.size());
  check("Candidate_AP_wbad_g", Candidate_AP_wbad_g.size());
  check("Candidate_AP_wcam_g", Candidate_AP_wcam_g.size());
  check("Candidate_AP_active_g", Candidate_AP_active_g.size());
  check("Candidate_AP_debug_state_g", Candidate_AP_debug_state_g.size());
  check("Candidate_AP_dynamic_reliability_weight_g",
        Candidate_AP_dynamic_reliability_weight_g.size());
  check("Candidate_AP_dynamic_risk_g", Candidate_AP_dynamic_risk_g.size());
  check("Candidate_AP_static_confidence_g",
        Candidate_AP_static_confidence_g.size());
  check("Candidate_AP_wdyn_g", Candidate_AP_wdyn_g.size());
  check("Candidate_AP_wstatic_g", Candidate_AP_wstatic_g.size());
  check("Candidate_AP_gate_front_g", Candidate_AP_gate_front_g.size());
  check("Candidate_AP_good_region_score_g",
        Candidate_AP_good_region_score_g.size());
  check("Candidate_AP_reliability_boundary_bonus_g",
        Candidate_AP_reliability_boundary_bonus_g.size());
  check("Candidate_AP_reliability_boundary_gate_g",
        Candidate_AP_reliability_boundary_gate_g.size());
  check("Candidate_AP_reliability_motion_gate_g",
        Candidate_AP_reliability_motion_gate_g.size());
  check("Candidate_AP_theta_motion_deg_g",
        Candidate_AP_theta_motion_deg_g.size());
  check("Candidate_AP_escape_score_g", Candidate_AP_escape_score_g.size());
  check("Candidate_AP_escape_threat_g", Candidate_AP_escape_threat_g.size());
  check("Candidate_AP_escape_clearance_gate_g",
        Candidate_AP_escape_clearance_gate_g.size());
  check("Candidate_AP_escape_lateral_gate_g",
        Candidate_AP_escape_lateral_gate_g.size());
  check("Candidate_AP_escape_side_g", Candidate_AP_escape_side_g.size());
  check("Candidate_AP_reveal_score_g", Candidate_AP_reveal_score_g.size());
  check("Candidate_AP_is_escape_injected_g",
        Candidate_AP_is_escape_injected_g.size());

  if (!mismatches.empty()) {
    ROS_ERROR_STREAM_THROTTLE(
        1.0,
        "[view_planner][candidate][debug_alignment] base="
            << n
            << " mismatches: "
            << mismatches);
  }
}

static void BuildWBadGrid2D()
{
  {
    pruneWBadSurfaceGateCacheIfNeeded_();
  }

  const int rows = Anchor_size;
  const int cols = (int)(2 * Horizon_search_range + 1);

  g_grid_rows = rows;
  g_grid_cols = cols;

  WBad_ray_end_pts_g.clear();
  WBad_ray_hit_pts_g.clear();
  WBad_ray_hit_dist_g.clear();
  WBad_ray_gate_g.clear();
  WBad_ray_has_hit_g.clear();

  if (rows <= 0 || cols <= 0) {
    g_wbad2d.clear();
    return;
  }

  g_wbad2d.assign(rows * cols, 1.0f);

  std::vector<Eigen::Vector3d> cell_pos(rows * cols, Eigen::Vector3d::Zero());

  {
    for (int r = 0; r < rows; ++r)
    {
      if (r < 0 || r >= (int)Anchor_points.size()) break;

      const Eigen::Vector3d& AP_ref = Anchor_points[r];
      int c = 0;
      for (int i = -Horizon_search_range; i <= Horizon_search_range; ++i, ++c)
      {
        const Eigen::Vector3d p =
            AP_ref + Dir_search * (static_cast<double>(i) * Octomap_Resolution_);
        const int id = idx2d(r, c);

        cell_pos[id] = p;
      }
    }
  }

  float max_candidate_dist = 0.0f;
  float max_any_candidate_dist = 0.0f;
  for (const Eigen::Vector3d& p : cell_pos) {
    if (!std::isfinite(p.x()) || !std::isfinite(p.y()) || !std::isfinite(p.z())) {
      continue;
    }
    const float d_cam = static_cast<float>((p - current_position_).norm());
    max_any_candidate_dist = std::max(max_any_candidate_dist, d_cam);
    if (!candidatePassesWCamPruning_(p)) continue;
    max_candidate_dist =
        std::max(max_candidate_dist, d_cam);
  }

  const float ray_distance_reference =
      (max_candidate_dist >= 1e-4f) ? max_candidate_dist : max_any_candidate_dist;

  if (!g_esdf_backend || ray_distance_reference < 1e-4f) {
    return;
  }

  const float two_pi = 2.0f * static_cast<float>(M_PI);
  const float lateral_res =
      std::max(0.05f, std::min(static_cast<float>(Anchor_step_size),
                               static_cast<float>(Octomap_Resolution_)));
  float ray_step_rad =
      std::atan2(0.5f * lateral_res, std::max(1.0f, ray_distance_reference));
  ray_step_rad = clampf(ray_step_rad,
                        1.0f * static_cast<float>(M_PI) / 180.0f,
                        5.0f * static_cast<float>(M_PI) / 180.0f);
  if (!std::isfinite(ray_step_rad) || ray_step_rad <= 1e-6f) {
    return;
  }
  int ray_count = std::max(
      g_wbad_min_ray_count,
      static_cast<int>(std::ceil(two_pi / ray_step_rad)));
  ray_count = std::min(ray_count, g_wbad_max_ray_count);
  if (ray_count <= 0) {
    return;
  }
  ray_step_rad = two_pi / static_cast<float>(ray_count);
  if (!std::isfinite(ray_step_rad) || ray_step_rad <= 1e-6f) {
    return;
  }

  std::vector<uint8_t> active_bins(ray_count, 0);
  std::vector<uint8_t> expanded_bins(ray_count, 0);
  std::vector<float> bin_max_candidate_dist(ray_count, 0.0f);

  // Active sectors skip only angular bins that no cheap-active candidate can
  // use. This is not a frame cache; the active set is rebuilt every step.
  {
    for (const Eigen::Vector3d& p : cell_pos) {
      if (!std::isfinite(p.x()) || !std::isfinite(p.y()) || !std::isfinite(p.z())) {
        continue;
      }
      if (!candidatePassesWCamPruning_(p)) {
        continue;
      }

      Eigen::Vector3d d = p - current_position_;
      const float d_cam = static_cast<float>(d.norm());
      d.z() = 0.0;
      if (d.head<2>().norm() < 1e-4 || d_cam < 1e-4f) {
        continue;
      }

      const int bin = angleToWBadBin_(std::atan2(d.y(), d.x()), ray_count);
      active_bins[bin] = 1;
      bin_max_candidate_dist[bin] =
          std::max(bin_max_candidate_dist[bin], d_cam);
    }
  }

  int active_count = 0;
  for (uint8_t v : active_bins) {
    if (v != 0) ++active_count;
  }

  // Fallback preserves bounded full-360 WBad when active sectors are disabled
  // or all candidates are pruned.
  bool fallback_full_360 =
      (!g_wbad_active_sector_enabled) || (active_count <= 0);
  if (fallback_full_360) {
    std::fill(expanded_bins.begin(), expanded_bins.end(), 1);
  } else {
    for (int bin = 0; bin < ray_count; ++bin) {
      if (active_bins[bin] == 0) continue;
      for (int offset = -g_wbad_neighbor_bins;
           offset <= g_wbad_neighbor_bins;
           ++offset) {
        expanded_bins[wrapWBadBin_(bin + offset, ray_count)] = 1;
      }
    }

    for (int bin = 0; bin < ray_count; ++bin) {
      if (expanded_bins[bin] == 0 || bin_max_candidate_dist[bin] > 1e-4f) {
        continue;
      }

      float nearest_dist = 0.0f;
      for (int radius = 1; radius < ray_count && nearest_dist <= 1e-4f; ++radius) {
        const int left = wrapWBadBin_(bin - radius, ray_count);
        const int right = wrapWBadBin_(bin + radius, ray_count);
        if (active_bins[left] != 0 && bin_max_candidate_dist[left] > 1e-4f) {
          nearest_dist = bin_max_candidate_dist[left];
        } else if (active_bins[right] != 0 && bin_max_candidate_dist[right] > 1e-4f) {
          nearest_dist = bin_max_candidate_dist[right];
        }
      }
      bin_max_candidate_dist[bin] =
          (nearest_dist > 1e-4f) ? nearest_dist : ray_distance_reference;
    }
  }

  int expanded_count = 0;
  for (uint8_t v : expanded_bins) {
    if (v != 0) ++expanded_count;
  }
  if (!fallback_full_360 && expanded_count <= 0) {
    fallback_full_360 = true;
    std::fill(expanded_bins.begin(), expanded_bins.end(), 1);
    expanded_count = ray_count;
  }

  const float global_ray_length = 1.2f * ray_distance_reference;
  const float global_max_active_candidate_dist =
      (max_candidate_dist >= 1e-4f) ? max_candidate_dist : ray_distance_reference;
  const float min_reasonable_ray_length = 1.0f;
  const float max_active_ray_length =
      std::max(min_reasonable_ray_length, 1.2f * global_max_active_candidate_dist);

  WBad_ray_end_pts_g.reserve(ray_count);
  WBad_ray_hit_pts_g.reserve(ray_count);
  WBad_ray_hit_dist_g.reserve(ray_count);
  WBad_ray_gate_g.reserve(ray_count);
  WBad_ray_has_hit_g.reserve(ray_count);

  {
    for (int ray_i = 0; ray_i < ray_count; ++ray_i)
    {
      const float ang = static_cast<float>(ray_i) * ray_step_rad;
      const Eigen::Vector3d ray_dir(std::cos(ang), std::sin(ang), 0.0);
      float ray_length = global_ray_length;
      if (!fallback_full_360) {
        const float bin_candidate_dist =
            (bin_max_candidate_dist[ray_i] > 1e-4f)
                ? bin_max_candidate_dist[ray_i]
                : global_max_active_candidate_dist;
        ray_length = 1.2f * bin_candidate_dist;
        ray_length = std::max(ray_length, min_reasonable_ray_length);
        ray_length = std::min(ray_length, max_active_ray_length);
      }
      const Eigen::Vector3d ray_end =
          current_position_ + static_cast<double>(ray_length) * ray_dir;

      if (expanded_bins[ray_i] == 0) {
        WBad_ray_end_pts_g.push_back(ray_end);
        WBad_ray_hit_pts_g.push_back(ray_end);
        WBad_ray_hit_dist_g.push_back(ray_length);
        WBad_ray_gate_g.push_back(1.0f);
        WBad_ray_has_hit_g.push_back(0);
        continue;
      }

      Eigen::Vector3d hit_point = ray_end;
      float hit_dist = ray_length;
      const bool have_hit =
          g_wbad_adaptive_ray_marching
              ? find_first_surface_hit_on_ray_adaptive_(current_position_,
                                                        ray_dir,
                                                        ray_length,
                                                        &hit_point,
                                                        &hit_dist)
              : find_first_surface_hit_on_ray_(ray_end,
                                               &hit_point,
                                               &hit_dist);
      float gate = 1.0f;
      if (have_hit) {
        if (!g_wbad_surface_gate_cache_enabled ||
            !getCachedWBadSurfaceGate_(hit_point, Octomap_Resolution_, &gate)) {
          gate = surface_view_gate_from_surface_point_(hit_point,
                                                       std::max(1e-4f, hit_dist));
          setCachedWBadSurfaceGate_(hit_point, Octomap_Resolution_, gate);
        }
      }

      WBad_ray_end_pts_g.push_back(ray_end);
      WBad_ray_hit_pts_g.push_back(have_hit ? hit_point : ray_end);
      WBad_ray_hit_dist_g.push_back(have_hit ? hit_dist : ray_length);
      WBad_ray_gate_g.push_back(gate);
      WBad_ray_has_hit_g.push_back(have_hit ? 1 : 0);
    }
  }

  const bool ray_arrays_ok =
      ((int)WBad_ray_end_pts_g.size() == ray_count) &&
      ((int)WBad_ray_hit_pts_g.size() == ray_count) &&
      ((int)WBad_ray_hit_dist_g.size() == ray_count) &&
      ((int)WBad_ray_gate_g.size() == ray_count) &&
      ((int)WBad_ray_has_hit_g.size() == ray_count);
  if (!ray_arrays_ok) {
    ROS_WARN_THROTTLE(
        1.0,
        "[view_planner] WBad debug ray arrays inconsistent; keeping default candidate gates");
    return;
  }

  auto wrap_angle_0_2pi = [two_pi](float a) -> float {
    while (a < 0.0f) a += two_pi;
    while (a >= two_pi) a -= two_pi;
    return a;
  };

  {
    for (int id = 0; id < rows * cols; ++id)
    {
      Eigen::Vector3d cand_vec = cell_pos[id] - current_position_;
      cand_vec.z() = 0.0;
      if (!std::isfinite(cand_vec.x()) || !std::isfinite(cand_vec.y()) ||
          !std::isfinite(cand_vec.z())) {
        g_wbad2d[id] = 1.0f;
        continue;
      }
      const double xy_norm = cand_vec.head<2>().norm();
      if (xy_norm < 1e-4 || ray_count <= 0) {
        g_wbad2d[id] = 1.0f;
        continue;
      }

      const float ang = wrap_angle_0_2pi(std::atan2(static_cast<float>(cand_vec.y()),
                                                    static_cast<float>(cand_vec.x())));
      const int ray_idx = angleToWBadBin_(ang, ray_count);
      g_wbad2d[id] = WBad_ray_gate_g[ray_idx];
    }
  }
}

void UpdateGoodRegionsFromCandidateGrid()
{
  Candidate_AP_good_region_outline_pts_g.clear();
  Candidate_AP_good_region_centroids_g.clear();
  Candidate_AP_good_region_sizes_g.clear();
  Candidate_AP_good_region_core_pts_g.clear();
  Candidate_AP_good_region_core_dist_g.clear();
  Candidate_AP_good_region_core_region_ids_g.clear();

  const int rows = g_grid_rows;
  const int cols = g_grid_cols;
  const int total = rows * cols;
  const bool size_ok =
      (rows > 0) &&
      (cols > 0) &&
      (total > 0) &&
      ((int)Candidate_AP_vec_g.size() >= total) &&
      ((int)Candidate_AP_good_region_score_g.size() >= total);

  if (!size_ok) return;

  std::vector<uint8_t> positive(total, 0);
  for (int id = 0; id < total; ++id) {
    const float s = Candidate_AP_good_region_score_g[id];
    positive[id] = (std::isfinite(s) && s > 0.0f) ? 1 : 0;
  }

  std::vector<uint8_t> visited(total, 0);
  const double half_x = 0.5 * Octomap_Resolution_;
  const double half_y = 0.5 * Anchor_step_size;

  auto is_positive = [&](int r, int c) -> bool {
    if (r < 0 || r >= rows) return false;
    if (c < 0 || c >= cols) return false;
    return positive[idx2d(r, c)] != 0;
  };

  const int kNbr4[4][2] = {
    {-1, 0},
    { 1, 0},
    { 0,-1},
    { 0, 1}
  };

  struct RegionSegment
  {
    Eigen::Vector3d a;
    Eigen::Vector3d b;
  };

  auto point_to_segment_distance_xy = [](const Eigen::Vector3d& p,
                                         const RegionSegment& seg) -> float {
    const Eigen::Vector2d q(p.x(), p.y());
    const Eigen::Vector2d a(seg.a.x(), seg.a.y());
    const Eigen::Vector2d b(seg.b.x(), seg.b.y());
    const Eigen::Vector2d ab = b - a;
    const double ab2 = ab.squaredNorm();
    double t = 0.0;
    if (ab2 > 1e-12) {
      t = (q - a).dot(ab) / ab2;
      t = std::max(0.0, std::min(1.0, t));
    }
    const Eigen::Vector2d proj = a + t * ab;
    return static_cast<float>((q - proj).norm());
  };

  for (int seed = 0; seed < total; ++seed) {
    if (!positive[seed] || visited[seed]) continue;

    std::queue<int> q;
    std::vector<int> cells;
    Eigen::Vector3d centroid_sum = Eigen::Vector3d::Zero();

    visited[seed] = 1;
    q.push(seed);

    while (!q.empty()) {
      const int id = q.front();
      q.pop();

      cells.push_back(id);
      centroid_sum += Candidate_AP_vec_g[id];

      const int r = id / cols;
      const int c = id % cols;
      for (const auto& nb : kNbr4) {
        const int nr = r + nb[0];
        const int nc = c + nb[1];
        if (!is_positive(nr, nc)) continue;
        const int nid = idx2d(nr, nc);
        if (visited[nid]) continue;
        visited[nid] = 1;
        q.push(nid);
      }
    }

    if (cells.empty()) continue;

    const int region_id = (int)Candidate_AP_good_region_centroids_g.size();
    Candidate_AP_good_region_centroids_g.push_back(
        centroid_sum / static_cast<double>(cells.size()));
    Candidate_AP_good_region_sizes_g.push_back((int)cells.size());

    std::vector<RegionSegment> region_segments;
    region_segments.reserve(cells.size() * 4);

    auto add_region_segment = [&](double x0, double y0,
                                  double x1, double y1,
                                  double z) {
      RegionSegment seg;
      seg.a = Eigen::Vector3d(x0, y0, z);
      seg.b = Eigen::Vector3d(x1, y1, z);
      region_segments.push_back(seg);
      Candidate_AP_good_region_outline_pts_g.push_back(seg.a);
      Candidate_AP_good_region_outline_pts_g.push_back(seg.b);
    };

    for (const int id : cells) {
      const int r = id / cols;
      const int c = id % cols;
      const Eigen::Vector3d& center = Candidate_AP_vec_g[id];
      const double x0 = center.x() - half_x;
      const double x1 = center.x() + half_x;
      const double y0 = center.y() - half_y;
      const double y1 = center.y() + half_y;
      const double z = center.z();

      if (!is_positive(r - 1, c)) {
        add_region_segment(x0, y0, x1, y0, z);
      }
      if (!is_positive(r + 1, c)) {
        add_region_segment(x0, y1, x1, y1, z);
      }
      if (!is_positive(r, c - 1)) {
        add_region_segment(x0, y0, x0, y1, z);
      }
      if (!is_positive(r, c + 1)) {
        add_region_segment(x1, y0, x1, y1, z);
      }
    }

    float max_edge_dist_m = -1.0f;
    std::vector<float> cell_edge_dist_m(cells.size(), 0.0f);
    for (size_t ci = 0; ci < cells.size(); ++ci) {
      const Eigen::Vector3d& p = Candidate_AP_vec_g[cells[ci]];
      float best_dist_m = 1e9f;
      for (const RegionSegment& seg : region_segments) {
        const float d_m = point_to_segment_distance_xy(p, seg);
        if (d_m < best_dist_m) best_dist_m = d_m;
      }
      if (!std::isfinite(best_dist_m) || best_dist_m > 1e8f) best_dist_m = 0.0f;
      cell_edge_dist_m[ci] = best_dist_m;
      if (best_dist_m > max_edge_dist_m) max_edge_dist_m = best_dist_m;
    }

    const float core_eps_m = 1e-4f;
    for (size_t ci = 0; ci < cells.size(); ++ci) {
      if (cell_edge_dist_m[ci] + core_eps_m < max_edge_dist_m) continue;
      Candidate_AP_good_region_core_pts_g.push_back(Candidate_AP_vec_g[cells[ci]]);
      Candidate_AP_good_region_core_dist_g.push_back(cell_edge_dist_m[ci]);
      Candidate_AP_good_region_core_region_ids_g.push_back(region_id);
    }
  }
}

static void ComputeBackPenaltyGateOnce()
{
  const int rows = Anchor_size;
  const int cols = (int)(2 * Horizon_search_range + 1);

  // heading (front direction)
  Eigen::Vector3d vhat = Body_dir_avg;
  vhat.z() = 0.0;
  const double vnorm = vhat.norm();
  const bool have_dir = (vnorm > 1e-3);
  if (have_dir) vhat /= vnorm;

  const bool grid_ok =
      (g_grid_rows == rows) &&
      (g_grid_cols == cols) &&
      ((int)g_wbad2d.size() == rows * cols);
  const int ray_count = static_cast<int>(WBad_ray_end_pts_g.size());
  const bool ray_debug_ok =
      (ray_count > 0) &&
      ((int)WBad_ray_has_hit_g.size() == ray_count);

  if (!have_dir || !grid_ok || !ray_debug_ok) {
    g_back_strength = 0.0f;
    return;
  }

  const float two_pi = 2.0f * static_cast<float>(M_PI);
  const float ray_step_rad = two_pi / static_cast<float>(ray_count);
  auto wrap_angle_0_2pi = [two_pi](float a) -> float {
    while (a < 0.0f) a += two_pi;
    while (a >= two_pi) a -= two_pi;
    return a;
  };

  // Mark unique ray-fan sectors that overlap the planner's front region.
  // The direction-bias strength is then driven by how many of those front rays
  // actually hit a surface, independent of the geometric w_bad gate value.
  std::vector<uint8_t> front_ray_mask(ray_count, 0);
  int front_total = 0;

  for (int r = 0; r < rows; ++r)
  {
    const Eigen::Vector3d& AP_ref = Anchor_points[r];
    int c = 0;
    for (int i = -Horizon_search_range; i <= Horizon_search_range; ++i, ++c)
    {
      const Eigen::Vector3d p =
          AP_ref + Dir_search * (static_cast<double>(i) * Octomap_Resolution_);
      if (!candidatePassesWCamPruning_(p)) continue;

      Eigen::Vector3d d = p - current_position_;
      d.z() = 0.0;
      const float s = (float)d.dot(vhat);
      if (s < kFrontStatsS) continue;

      const double xy_norm = d.head<2>().norm();
      if (xy_norm < 1e-4) continue;

      const float ang = wrap_angle_0_2pi(std::atan2(static_cast<float>(d.y()),
                                                    static_cast<float>(d.x())));
      int ray_idx = static_cast<int>(std::floor(ang / ray_step_rad));
      if (ray_idx < 0) ray_idx = 0;
      if (ray_idx >= ray_count) ray_idx = ray_count - 1;
      front_ray_mask[ray_idx] = 1;
    }
  }

  int front_hit_count = 0;
  for (int ray_idx = 0; ray_idx < ray_count; ++ray_idx) {
    if (front_ray_mask[ray_idx] == 0) continue;
    front_total++;
    if (WBad_ray_has_hit_g[ray_idx] != 0) {
      front_hit_count++;
    }
  }

  float x = 1.0f;
  float lambda = 0.0f;
  if (front_total > 0) {
    x = static_cast<float>(front_hit_count) / (float)front_total;
    lambda = 1.0f - x * x;
  }

  g_back_strength = lambda;
}

void PathGrow()
{
  g_i_raw_now = 0.0f;
  g_i_raw_min = std::numeric_limits<float>::infinity();
  g_i_raw_max = -std::numeric_limits<float>::infinity();

  Candidate_AP_vec_g.clear();
  Candidate_AP_state_g.clear();
  Candidate_AP_debug_state_g.clear();

  Candidate_AP_score_g.clear();
  Candidate_AP_i_raw_g.clear();
  Candidate_AP_raw_score_g.clear();
  Candidate_AP_wbad_g.clear();
  Candidate_AP_dynamic_reliability_weight_g.clear();
  Candidate_AP_reliability_boundary_bonus_g.clear();
  Candidate_AP_reliability_boundary_gate_g.clear();
  Candidate_AP_reliability_motion_gate_g.clear();
  Candidate_AP_theta_motion_deg_g.clear();
  Candidate_AP_escape_score_g.clear();
  Candidate_AP_escape_threat_g.clear();
  Candidate_AP_escape_clearance_gate_g.clear();
  Candidate_AP_escape_lateral_gate_g.clear();
  Candidate_AP_escape_side_g.clear();
  Candidate_AP_reveal_score_g.clear();
  Candidate_AP_is_escape_injected_g.clear();
  g_dynamic_escape_injected_candidate_count = 0;
  g_dynamic_escape_injected_exact_rejected_count = 0;
  g_dynamic_escape_injected_safety_wcam_rejected_count = 0;
  g_dynamic_escape_injected_invalid_rejected_count = 0;
  g_dynamic_escape_best_injected_score = -1e9f;
  Candidate_AP_dynamic_risk_g.clear();
  Candidate_AP_static_confidence_g.clear();
  Candidate_AP_wdyn_g.clear();
  Candidate_AP_wstatic_g.clear();
  WBad_ray_end_pts_g.clear();
  WBad_ray_hit_pts_g.clear();
  WBad_ray_hit_dist_g.clear();
  WBad_ray_gate_g.clear();
  WBad_ray_has_hit_g.clear();
  Candidate_AP_wcam_g.clear();
  Candidate_AP_active_g.clear();
  Candidate_AP_gate_front_g.clear();
  Candidate_AP_good_region_score_g.clear();
  Candidate_AP_good_region_outline_pts_g.clear();
  Candidate_AP_good_region_centroids_g.clear();
  Candidate_AP_good_region_sizes_g.clear();
  Candidate_AP_good_region_core_pts_g.clear();
  Candidate_AP_good_region_core_dist_g.clear();
  Candidate_AP_good_region_core_region_ids_g.clear();
  g_dynamic_reliability_frame_stats = DynamicReliabilityFrameStats();
  g_reliability_boundary_exploration_frame_stats =
      ReliabilityBoundaryExplorationFrameStats();

  // Escape mode is a scoring mode. It relaxes candidate prefilters for this
  // frame but keeps WBad/ESDF hard rejection intact.
  BuildDynamicEscapeContext_();

  // 1) Build WBad every planning step. Optimizations reduce per-step work but
  // do not delay WBad reaction across frames.
  BuildWBadGrid2D();

  // 2) compute the continuous direction-bias strength once per planning step
  ComputeBackPenaltyGateOnce();

  // 3) run per-row sampling/scoring (uses the precomputed full-grid w_bad)
  for (int i = Anchor_index; i < Anchor_index + Anchor_size; ++i)
  {
    Adjust_AP_Body_polyfit(Anchor_points[i - Anchor_index],
                           Sample_points[i],
                           i - Anchor_index);
  }

  ApplyDynamicReliabilityBoundaryExploration_();
  AppendDynamicEscapeObjectCentricCandidates_();
  ApplyDynamicEscapeSideCommitment_();
  assertCandidateDebugVectorsAligned_();

  UpdateGoodRegionsFromCandidateGrid();
}

Eigen::Vector3d run_IGO_ViewPlanner()
{
  g_candidate_occlusion_frame_stats = CandidateOcclusionFrameStats();
  // update current camera position
  current_position_.x() = g_T_w_c_igo(0, 3);
  current_position_.y() = g_T_w_c_igo(1, 3);
  current_position_.z() = g_T_w_c_igo(2, 3);

  // 1) Health check: SLAM q + prev view availability
  // 2) Lock the grid frame once and then keep using the same axes forever.
  LockGridFrameOnce_();

  // 3) Update anchor grid around current position
  Generate_TP_();

  // 4) Build candidates + scores
  PathGrow();

  int n_candidates = Candidate_AP_score_g.size();
  int n_valid = 0;
  int n_blocked_front = 0;
  int n_occluded = 0;
  int n_pruned = 0;
  int n_wcam_pruned = 0;
  int n_wbad_pruned = 0;
  for (int i = 0; i < n_candidates; ++i) {
    if (Candidate_AP_score_g[i] > -1e8f) {
      n_valid++;
    }
    if (i < (int)Candidate_AP_active_g.size() && Candidate_AP_active_g[i] == 0) {
      n_pruned++;
    }
    if (i < (int)Candidate_AP_debug_state_g.size()) {
      if (Candidate_AP_debug_state_g[i] == DBG_WCAM_PRUNED) {
        n_wcam_pruned++;
      } else if (Candidate_AP_debug_state_g[i] == DBG_WBAD_PRUNED) {
        n_wbad_pruned++;
      } else if (Candidate_AP_debug_state_g[i] == DBG_OCCLUDED) {
        n_occluded++;
      }
    }
    if (i < (int)Candidate_AP_gate_front_g.size() && Candidate_AP_gate_front_g[i] == 0) {
      n_blocked_front++;
    }
  }

  // 5) Sanity stats (sizes) + forward gate strength
  const bool size_ok =
      (!Candidate_AP_score_g.empty()) &&
      (Candidate_AP_vec_g.size() == Candidate_AP_score_g.size());

  int best_i = -1;
  float best_s = -1e9f;
  {
    if (size_ok) {
      for (int i = 0; i < (int)Candidate_AP_score_g.size(); ++i) {
        if (Candidate_AP_score_g[i] > best_s) {
          best_s = Candidate_AP_score_g[i];
          best_i = i;
        }
      }
    }
  }
  logDynamicReliabilitySummary_(best_i);
  logReliabilityBoundaryExplorationSummary_(best_i);

  if (best_i >= 0 && best_i < (int)Candidate_AP_i_raw_g.size()) {
    g_i_raw_now = Candidate_AP_i_raw_g[best_i];
  }
  if (best_i >= 0 && best_s > 1e-6f && size_ok)
  {
    best_view_point_ = Candidate_AP_vec_g[best_i];

    // update previous-best state
    g_prev_view_point = best_view_point_;
    g_have_prev_view  = true;
  }
  else
  {
    const bool have_last_candidate = !Candidate_AP_vec_g.empty();
    const char* fallback_source = "prev_best_view";

    if (g_have_prev_view)
    {
      best_view_point_ = g_prev_view_point;
    }
    else if (have_last_candidate)
    {
      best_view_point_ = Candidate_AP_vec_g.back();
      fallback_source = "last_candidate_bootstrap";
    }
    else
    {
      best_view_point_ = g_prev_view_point;
      fallback_source = "prev_best_view_uninitialized";
    }

  }

  // bookkeeping as before
  Anchor_points_fixed[Anchor_index] = true;
  Anchor_index++;
  Generate_TP_();

  int length_AP = (int)Sample_points.size();
  if (length_AP >= 2) {
    Eigen::Vector3d Add_AP =
        Sample_points.back() + (Sample_points[length_AP - 1] - Sample_points[length_AP - 2]);
    Sample_points.push_back(Add_AP);
  }

  return best_view_point_;
}
