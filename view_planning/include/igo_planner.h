/*
 * @file controller.cpp
 * @author Zhihao Wang(19B953031@stu.hit.edu.cn), Haoyao Chen(hychen5@hit.edu.cn), Shiwu Zhang, Yunjiang Lou. 
 * @date 2023-05-20
 * 
 * @copyright Copyright (c) 2023, nROS-Lab, HITsz
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

* This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more details.

* You should have received a copy of the GNU General Public License along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

#ifndef IGO_PLANNER_H
#define IGO_PLANNER_H

/*
Information Gradient Local View Planner-IGO view planner
*/

#include <ros/ros.h>
#include <ros/console.h>
#include <log4cxx/logger.h>

#include <vector>
#include <iostream>
#include <string>
#include <octomap/octomap.h>
#include <nav_msgs/Path.h>
#include <geometry_msgs/PointStamped.h>
// #include <cmath>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/Dense>
#include <fstream>

#include <tf/transform_broadcaster.h>
#include <tf/transform_listener.h>

#include <chrono>

#include "safety_layer.h"   // safety::Params

#include "infomation_cal.h"
#include <numeric>

#include <unordered_map>
#include <queue>
#include <list>
#include <mutex>

using namespace std;
using namespace Eigen;

#define TIME_CONSUMING_COUNT 0

// Preset Trajectory
extern vector<Eigen::Vector3d> Anchor_points;

extern Eigen::Matrix3d R3_world_robot_curr;

extern Eigen::Vector3d Body_dir;
extern Eigen::Vector3d Body_dir_init;
extern std::list<Eigen::Vector3d> Dir_queue;
extern Eigen::Vector3d Body_dir_avg;

extern Eigen::Matrix3d Rot_90;
extern Eigen::Vector3d Dir_search;

// Eigen::Vector3d Init_dir(1,0,0);
// Path
extern vector<Eigen::Vector3d> Sample_points;
extern vector<bool> Anchor_points_fixed;
extern std::vector<Eigen::Vector3d> bp_position_sequence; // mpc优化点序列

extern int Anchor_index;

extern std::vector<Eigen::Vector3d> Candidate_AP_vec_g;
extern std::vector<safety::State> Candidate_AP_state_g;


// Heatmap debug per candidate (same size as Candidate_AP_vec_g)
extern std::vector<float> Candidate_AP_score_g;   // final score_out (0 if rejected)
extern std::vector<float> Candidate_AP_raw_score_g; // raw score S (before forward/gaze penalties)
extern std::vector<float> Candidate_AP_wbad_g;    // ray geometry gate (0/1)
extern std::vector<float> Candidate_AP_dynamic_reliability_weight_g; // W_dyn * W_static
extern std::vector<float> Candidate_AP_reliability_boundary_bonus_g; // E_boundary pseudo-info
extern std::vector<float> Candidate_AP_reliability_boundary_gate_g;  // G_boundary
extern std::vector<float> Candidate_AP_reliability_motion_gate_g;    // G_motion
extern std::vector<float> Candidate_AP_theta_motion_deg_g;           // angle to motion direction
extern std::vector<float> Candidate_AP_escape_score_g;               // dynamic visual escape score
extern std::vector<float> Candidate_AP_escape_threat_g;              // frame threat used for escape score
extern std::vector<float> Candidate_AP_escape_clearance_gate_g;       // parallax clearance gate
extern std::vector<float> Candidate_AP_escape_lateral_gate_g;         // lateral/parallax gate
extern std::vector<int> Candidate_AP_escape_side_g;                  // +1 left, -1 right, 0 none
extern std::vector<float> Candidate_AP_reveal_score_g;               // static/background reveal score
extern std::vector<uint8_t> Candidate_AP_is_escape_injected_g;       // 1 if object-centric escape candidate
extern std::vector<Eigen::Vector3d> WBad_ray_end_pts_g;   // ray end points used for ESDF casting
extern std::vector<Eigen::Vector3d> WBad_ray_hit_pts_g;   // first occupied hit along each ray
extern std::vector<float> WBad_ray_hit_dist_g;            // hit distance from camera [m]
extern std::vector<float> WBad_ray_gate_g;                // ray gate (0/1) from hit geometry
extern std::vector<uint8_t> WBad_ray_has_hit_g;           // 1 if ray hit OCCUPIED
extern std::vector<float> Candidate_AP_wcam_g;    // camera distance weight
extern std::vector<uint8_t> Candidate_AP_active_g; // 1 if candidate survived early pruning
extern std::vector<uint8_t> Candidate_AP_gate_front_g; // ComputeBackPenaltyGateOnce: in front cone
extern std::vector<Eigen::Vector3d> Candidate_AP_good_region_outline_pts_g; // LINE_LIST pairs
extern std::vector<Eigen::Vector3d> Candidate_AP_good_region_centroids_g;
extern std::vector<int> Candidate_AP_good_region_sizes_g;
extern std::vector<Eigen::Vector3d> Candidate_AP_good_region_core_pts_g;
extern std::vector<float> Candidate_AP_good_region_core_dist_g; // meters to nearest region edge
extern std::vector<int> Candidate_AP_good_region_core_region_ids_g;


// Debug visualization state per candidate (why it's accepted/rejected)
// Debug visualization state per candidate (why it's accepted/rejected)
enum CandidateDebugState : uint8_t
{
  DBG_FREE_VALID = 0,          // FREE (valid)
  DBG_OCCLUDED = 1,            // occluded (behind obstacle)
  DBG_UNKNOWN = 2,             // unknown
  DBG_OCCUPIED_NEAR = 3,       // OCCUPIED and camera too close -> score=0
  DBG_OCCUPIED_FAR = 4,        // OCCUPIED but camera clearance ok -> valid
  DBG_WCAM_PRUNED = 5,         // rejected before expensive scoring by camera-distance weight
  DBG_WBAD_PRUNED = 6          // rejected before expensive scoring by WBad geometry gate
};

// igo_planner.h

struct WBadOptimizationParams
{
  bool active_sector_enabled = true;
  int min_ray_count = 36;
  int max_ray_count = 96;
  int neighbor_bins = 1;

  bool adaptive_ray_marching = true;
  float ray_step_min_m = 0.06f;
  float ray_step_max_m = 0.30f;
  float clearance_step_scale = 0.70f;

  bool surface_gate_cache_enabled = true;
  double surface_gate_cache_timeout_s = 1.0;
  int surface_gate_cache_max_cells = 10000;

  bool visualization_recompute_normals = false;
};

struct CandidateOcclusionParams
{
  std::string mode = "wbad_gate";
  float wbad_margin_m = 0.25f;
  bool use_neighbor_bins = true;
  int neighbor_radius_bins = 1;
  bool compare_wbad_gate_to_exact = false;
};

struct DynamicReliabilityScoringParams
{
  bool enable_dynamic_reliability_scoring = true;
  int dynamic_reliability_radius_voxels = 2;
  float dynamic_penalty_gain = 0.85f;
  float min_dynamic_weight = 0.05f;
  float min_static_weight = 0.25f;
  float max_static_weight = 1.10f;

  bool enable_dynamic_reliability_boundary_exploration = false;
  float reliability_boundary_red_threshold = 0.35f;
  float reliability_boundary_green_threshold = 0.70f;
  int reliability_boundary_radius_cells = 2;
  float reliability_boundary_exploration_gain = 0.10f;
  float reliability_boundary_exploration_cap_ratio = 0.20f;
  float reliability_boundary_motion_theta_start_deg = 10.0f;
  float reliability_boundary_motion_theta_end_deg = 70.0f;
};

struct DynamicEscapeScoringParams
{
  bool enable_dynamic_escape_scoring = true;

  float activation_threat = 0.20f;
  float release_threat = 0.08f;
  float hold_time_s = 1.0f;

  float max_object_distance_m = 6.0f;
  float front_angle_deg = 80.0f;
  float prediction_time_s = 0.7f;

  float escape_gain = 3.0f;
  float reveal_gain = 1.0f;
  float info_gain_weight = 0.25f;
  float boundary_weight = 0.3f;

  float lateral_gamma = 1.2f;
  float projected_clearance_margin_deg = 3.0f;

  float escape_wcam_min = 0.5f;
  float min_relax = 0.75f;
  float min_evidence_gate = 0.50f;
  float min_size_gate = 0.25f;

  bool relax_look_penalty = true;
  bool relax_direction_penalty = true;

  bool enable_object_centric_candidates = true;
  std::vector<float> lateral_offsets = {0.6f, 1.0f, 1.4f, 2.0f};
  std::vector<float> forward_offsets = {-0.4f, 0.0f, 0.4f, 0.8f};

  float side_commit_time_s = 1.0f;
  float side_switch_ratio = 1.30f;
  float wrong_side_penalty = 0.50f;
};

// One debug label per Candidate_AP_vec_g entry (same size)
extern std::vector<uint8_t> Candidate_AP_debug_state_g;


namespace safety { class IEsdfQuery; }
namespace view_planner { class DynamicFeatureFilter; }

// 初始化参考轨迹
void Init_Anchor_points();

// 初始化锚点
void Init_Sample_points();

void igo_view_planner(octomap::OcTree *map_tree);

// ===============================
// Safety backend injection (called from view_planning.cpp)
// ===============================
void set_esdf_query_backend(const safety::IEsdfQuery* q);
void set_safety_params(const safety::Params& p);
void set_candidate_wcam_pruning(bool enabled, float min_wcam);
void set_wbad_optimization_params(const WBadOptimizationParams& p);
void set_candidate_occlusion_params(const CandidateOcclusionParams& p);
void set_dynamic_reliability_scoring_params(
    const DynamicReliabilityScoringParams& p);
void set_dynamic_escape_scoring_params(
    const DynamicEscapeScoringParams& p);
void setDynamicFeatureFilter(const view_planner::DynamicFeatureFilter* filter);
bool get_wbad_visualization_recompute_normals();
float get_back_strength();
void UpdateGoodRegionsFromCandidateGrid();

Eigen::Vector3d run_IGO_ViewPlanner();

#endif /* IGO_PLANNER_H */
