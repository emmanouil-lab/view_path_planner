#pragma once

#include <cstdint>
#include <algorithm>
#include <cmath>

// Pure policy layer (no voxblox dependency). Uses only simple math types.

namespace safety {

enum class State : uint8_t {
  OCCUPIED = 0,
  FREE     = 1,
  UNKNOWN  = 2
};

struct Result {
  State state = State::UNKNOWN;
  float clearance_m = 0.0f;  // meaningful only when state == FREE
};

struct Params {
  float clearance_threshold_m = 0.6f;
  float unknown_bonus_factor  = 1.15f;  // +15%

  // --- Occlusion gate params (ray check) ---
  float ray_step_m          = 0.10f;   // sampling step along the ray (m)
  float ray_hit_clearance_m = 0.05f;   // FREE but too close -> treat as hit
  bool  ray_unknown_as_hit  = false;  // if true, UNKNOWN on ray => occluded

    // --- Viewpoint policy extras ---
  float occupied_min_range_m = 1.5f;  // penalty όταν OCCUPIED target είναι πολύ κοντά
  float ray_end_margin_m     = 0.35f; // allow OCCUPIED hit κοντά στο endpoint (m)

};

/// SafetyFilter:
/// - OCCUPIED -> score=0
/// - FREE + clearance<threshold -> score=0
/// - FREE + safe -> score=InfoScore
/// - UNKNOWN -> score=InfoScore * bonus
inline float applyFilter(float info_score, const Result& r, const Params& p) {
  if (info_score <= 0.0f) return 0.0f;

  switch (r.state) {
    case State::OCCUPIED:
      return 0.0f;

    case State::FREE:
      if (r.clearance_m < p.clearance_threshold_m) return 0.0f;
      return info_score;

    case State::UNKNOWN:
    default:
      return info_score * std::max(0.0f, p.unknown_bonus_factor);
  }
}

}  // namespace safety
    