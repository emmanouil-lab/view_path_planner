#pragma once

#include <memory>
#include <mutex>
#include <string>

#include <ros/ros.h>
#include <geometry_msgs/Point.h>

#include "safety_layer.h"

// Voxblox
#include <voxblox_msgs/Layer.h>

namespace safety {

/// Interface ώστε ο planner να βλέπει μόνο "query point -> state+clearance".
class IEsdfQuery {
public:
  virtual ~IEsdfQuery() = default;

  /// Returns: {state, clearance}
  virtual Result query(const geometry_msgs::Point& p_odom) const = 0;

  /// Returns signed ESDF distance in meters when available.
  /// Positive in free space, non-positive in/at obstacles.
  virtual bool querySignedDistance(const geometry_msgs::Point& p_odom,
                                   float* signed_distance_m) const {
    if (!signed_distance_m) return false;
    const Result r = query(p_odom);
    if (r.state == State::UNKNOWN) return false;
    *signed_distance_m = (r.state == State::FREE) ? r.clearance_m : 0.0f;
    return true;
  }

  /// Optional: batch query (για να κρατήσεις 20Hz με πολλά candidates)
  /// Default implementation: loop over query().
  virtual bool queryBatch(const std::vector<geometry_msgs::Point>& pts_odom,
                          std::vector<Result>& out) const {
    out.resize(pts_odom.size());
    for (size_t i = 0; i < pts_odom.size(); ++i) out[i] = query(pts_odom[i]);
    return true;
  }
};

/// Voxblox ESDF query backend:
/// - subscribes to a voxblox_msgs/Layer topic
///   (e.g. /esdf_server/esdf_map_out)
/// - deserializes into a voxblox::Layer<EsdfVoxel>
/// - queries distance via voxblox::EsdfMap API
class VoxbloxEsdfQuery final : public IEsdfQuery {
public:
  struct Config {
    std::string esdf_layer_topic =
        "/esdf_server/esdf_map_out";
    bool interpolate = true;             // use interpolated distance
    double occupied_distance_m = 0.0;    // distance <= this => OCCUPIED
    double max_query_distance_m = 6.0;   // optional clamp for sanity (not required)
  };

  VoxbloxEsdfQuery() = delete;
  explicit VoxbloxEsdfQuery(const ros::NodeHandle& nh, const Config& cfg);
~VoxbloxEsdfQuery() override;


  Result query(const geometry_msgs::Point& p_odom) const override;
  bool querySignedDistance(const geometry_msgs::Point& p_odom,
                           float* signed_distance_m) const override;

  bool queryBatch(const std::vector<geometry_msgs::Point>& pts_odom,
                  std::vector<Result>& out) const override;

  bool isReady() const;

private:
  void layerCallback(const voxblox_msgs::LayerConstPtr& msg);

  ros::NodeHandle nh_;
  ros::Subscriber sub_;

  Config cfg_;

  // We keep a local copy of the ESDF layer/map.
  // Guarded by mutex because callback updates while planner queries.
  mutable std::mutex mtx_;
  bool ready_ = false;

  // Pimpl-ish storage (defined in .cpp to keep includes minimal here)
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace safety
