#include "esdf_query.h"

#include <Eigen/Core>

// Voxblox core
#include <voxblox/core/esdf_map.h>
#include <voxblox/core/layer.h>
#include <voxblox/core/voxel.h>

// Voxblox ROS conversions (deserializeMsgToLayer)
#include <voxblox_ros/conversions.h>

namespace safety {

struct VoxbloxEsdfQuery::Impl {
  // Underlying ESDF layer we keep updated.
  voxblox::Layer<voxblox::EsdfVoxel>::Ptr esdf_layer;

  // Map wrapper provides getDistanceAtPosition() + batch queries.
  voxblox::EsdfMap::Ptr esdf_map;

  bool interpolate = true;

  Impl() = default;
};
VoxbloxEsdfQuery::~VoxbloxEsdfQuery() = default;


VoxbloxEsdfQuery::VoxbloxEsdfQuery(const ros::NodeHandle& nh, const Config& cfg)
    : nh_(nh), cfg_(cfg), impl_(std::make_unique<Impl>()) {
  impl_->interpolate = cfg_.interpolate;

  sub_ = nh_.subscribe<voxblox_msgs::Layer>(
      cfg_.esdf_layer_topic, 1, &VoxbloxEsdfQuery::layerCallback, this);

  ROS_INFO_STREAM("[VoxbloxEsdfQuery] Subscribing to ESDF layer topic: " << cfg_.esdf_layer_topic);
}

bool VoxbloxEsdfQuery::isReady() const {
  std::lock_guard<std::mutex> lk(mtx_);
  return ready_ && impl_ && impl_->esdf_map;
}

void VoxbloxEsdfQuery::layerCallback(const voxblox_msgs::LayerConstPtr& msg) {
  if (!msg) return;

  std::lock_guard<std::mutex> lk(mtx_);

  // (Re)create layer if needed (e.g., first message or changed params)
  const float voxel_size = static_cast<float>(msg->voxel_size);
  const size_t vps = static_cast<size_t>(msg->voxels_per_side);

  if (!impl_->esdf_layer) {
    impl_->esdf_layer = std::make_shared<voxblox::Layer<voxblox::EsdfVoxel>>(voxel_size, vps);
    impl_->esdf_map = std::make_shared<voxblox::EsdfMap>(impl_->esdf_layer);
  } else {
    // If config changed (rare), rebuild cleanly.
    if (std::abs(impl_->esdf_layer->voxel_size() - voxel_size) > 1e-6f ||
        impl_->esdf_layer->voxels_per_side() != vps) {
      impl_->esdf_layer = std::make_shared<voxblox::Layer<voxblox::EsdfVoxel>>(voxel_size, vps);
      impl_->esdf_map = std::make_shared<voxblox::EsdfMap>(impl_->esdf_layer);
    }
  }

  // Deserialize message into our local layer.
  // This uses msg->action (UPDATE/MERGE/RESET) internally.
  const bool ok = voxblox::deserializeMsgToLayer<voxblox::EsdfVoxel>(*msg, impl_->esdf_layer.get());
  if (!ok) {
    ready_ = false;
    ROS_WARN_THROTTLE(1.0, "[VoxbloxEsdfQuery] Failed to deserialize ESDF layer msg.");
    return;
  }

  ready_ = true;
}

Result VoxbloxEsdfQuery::query(const geometry_msgs::Point& p_odom) const {
  // Fast path: if no map yet.
  {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!ready_ || !impl_ || !impl_->esdf_map) {
      return Result{State::UNKNOWN, 0.0f};
    }
  }

  // Copy shared pointer under lock, query outside lock (avoids long lock if batch)
  voxblox::EsdfMap::Ptr map;
  bool interpolate = true;
  {
    std::lock_guard<std::mutex> lk(mtx_);
    map = impl_->esdf_map;
    interpolate = impl_->interpolate;
  }

  const Eigen::Vector3d pos(p_odom.x, p_odom.y, p_odom.z);

  double dist = 0.0;
  const bool observed = map->getDistanceAtPosition(pos, interpolate, &dist);

  if (!observed) {
    return Result{State::UNKNOWN, 0.0f};
  }

  // Voxblox ESDF distance: typically >0 in free space, <=0 inside/at obstacle.
  if (dist <= cfg_.occupied_distance_m) {
    return Result{State::OCCUPIED, 0.0f};
  }

  // FREE
  float clearance = static_cast<float>(dist);
  // Optional clamp (not required, but can prevent crazy values)
  if (cfg_.max_query_distance_m > 0.0) {
    clearance = std::min(clearance, static_cast<float>(cfg_.max_query_distance_m));
  }
  return Result{State::FREE, clearance};
}

bool VoxbloxEsdfQuery::querySignedDistance(const geometry_msgs::Point& p_odom,
                                           float* signed_distance_m) const {
  if (!signed_distance_m) return false;

  {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!ready_ || !impl_ || !impl_->esdf_map) {
      return false;
    }
  }

  voxblox::EsdfMap::Ptr map;
  bool interpolate = true;
  {
    std::lock_guard<std::mutex> lk(mtx_);
    map = impl_->esdf_map;
    interpolate = impl_->interpolate;
  }

  const Eigen::Vector3d pos(p_odom.x, p_odom.y, p_odom.z);
  double dist = 0.0;
  const bool observed = map->getDistanceAtPosition(pos, interpolate, &dist);
  if (!observed) {
    return false;
  }

  *signed_distance_m = static_cast<float>(dist);
  return true;
}

bool VoxbloxEsdfQuery::queryBatch(const std::vector<geometry_msgs::Point>& pts_odom,
                                 std::vector<Result>& out) const {
  out.clear();
  out.resize(pts_odom.size(), Result{State::UNKNOWN, 0.0f});

  // If not ready, return unknowns.
  {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!ready_ || !impl_ || !impl_->esdf_map) {
      return true;
    }
  }

  voxblox::EsdfMap::Ptr map;
  bool interpolate = true;
  {
    std::lock_guard<std::mutex> lk(mtx_);
    map = impl_->esdf_map;
    interpolate = impl_->interpolate;
  }

  // Use voxblox batch API if you want (it doesn't expose interpolate flag).
  // For simplicity + correctness with interpolate option, we do per-point here.
  // Cost: ~200 points * 20Hz is still fine.
  for (size_t i = 0; i < pts_odom.size(); ++i) {
    const Eigen::Vector3d pos(pts_odom[i].x, pts_odom[i].y, pts_odom[i].z);

    double dist = 0.0;
    const bool observed = map->getDistanceAtPosition(pos, interpolate, &dist);

    if (!observed) {
      out[i] = Result{State::UNKNOWN, 0.0f};
      continue;
    }

    if (dist <= cfg_.occupied_distance_m) {
      out[i] = Result{State::OCCUPIED, 0.0f};
      continue;
    }

    float clearance = static_cast<float>(dist);
    if (cfg_.max_query_distance_m > 0.0) {
      clearance = std::min(clearance, static_cast<float>(cfg_.max_query_distance_m));
    }
    out[i] = Result{State::FREE, clearance};
  }

  return true;
}

}  // namespace safety
