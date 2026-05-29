# View Path Planner

This repository folder contains the `view_planning` ROS package used to select the next best view point for the UAV. The active entry point is the C++ node `view_planning_node`, launched through a single launch file:

```bash
roslaunch view_planning view_point_planner.launch
```

The package consumes odometry, the local RTAB-Map point cloud, dynamic object markers, and a Voxblox ESDF layer. It outputs the selected best view point plus a small set of visualization topics that are useful for RViz inspection.

## Active Launch File

Only one launch file is kept in this package:

```text
view_planning/launch/view_point_planner.launch
```

It loads `config/view_planner_params.yaml` and starts:

```text
pkg:  view_planning
type: view_planning_node
name: view_planning_node
```

Launch arguments:

```text
esdf_layer_topic  default: /esdf_server/esdf_map_out
world_frame       default: odom
camera_frame      default: uav1/front_rgbd/aligned_depth_to_color_optical
planner_config    default: $(find view_planning)/config/view_planner_params.yaml
```

Example with overrides:

```bash
roslaunch view_planning view_point_planner.launch \
  world_frame:=odom \
  camera_frame:=uav1/front_rgbd/aligned_depth_to_color_optical \
  esdf_layer_topic:=/esdf_server/esdf_map_out
```

## Main Inputs

The main node currently subscribes to:

```text
/rtabmap/odom                         nav_msgs/Odometry
/rtabmap/odom_local_map               sensor_msgs/PointCloud2
/uav1/mavros/imu/data                 sensor_msgs/Imu
/onboard_detector/dynamic_bboxes      visualization_msgs/MarkerArray
/esdf_server/esdf_map_out             voxblox_msgs/Layer
```

The dynamic bounding box topic and ESDF layer topic are configurable in `config/view_planner_params.yaml` and the launch file.

## Main Outputs

The final planner output is:

```text
/best_view_point                      geometry_msgs/PointStamped
```

The visualization topics intentionally kept are:

```text
/camera_marker
/visualization_candidate_points
/visualization_wbad_geometry
/visualization_info_voxels
/visualization_traject
```

Do not re-add removed debug or timing topics unless there is a clear reason. The package was cleaned to avoid noisy logs and unused visualization/debug publishers.

## Important Files

```text
view_planning/launch/view_point_planner.launch
```

Main launch file for the planner.

```text
view_planning/config/view_planner_params.yaml
```

Planner parameters: frames, candidate grid, WBad settings, ESDF safety settings, dynamic reliability, dynamic escape behavior, and visualization rate.

```text
view_planning/src/view_planning.cpp
```

ROS node glue: subscriptions, parameter loading, callbacks, planner execution loop, and output publishers.

```text
view_planning/src/igo_planner.cpp
view_planning/include/view_planning/igo_planner.h
```

Core next-best-view planner logic, candidate generation, scoring, WBad/ESDF checks, dynamic reliability, and trajectory selection.

```text
view_planning/src/dynamic_feature_filter.cpp
view_planning/include/view_planning/dynamic_feature_filter.h
```

Filters local-map points using dynamic object boxes and short-term dynamic memory.

```text
view_planning/src/esdf_query_voxblox.cpp
view_planning/include/view_planning/esdf_query.h
```

Voxblox ESDF integration used for obstacle/safety checks.

```text
view_planning/src/infomation_cal.cpp
view_planning/include/view_planning/infomation_cal.h
```

Information gain and neighbor-cell calculations. `Get_Neighbor_Info` is used by the planner and should be kept.

## Build

From the workspace root:

```bash
source /opt/ros/noetic/setup.zsh
catkin build view_planning
source devel/setup.zsh
```

## Run

Start the dependencies first: RTAB-Map/local map, odometry, TF, and the ESDF server. Then run:

```bash
roslaunch view_planning view_point_planner.launch
```

Check the selected point:

```bash
rostopic echo /best_view_point
```

## Notes For The Next Maintainer

- Keep the planner logic separate from debug/diagnostic publishing. Timing logs, diagnostic arrays, SLAM-quality debug strings, odom monitor topics, and extra visualization topics were removed intentionally.
- WBad geometry, ESDF safety, dynamic feature filtering, dynamic reliability, and dynamic escape affect planner behavior. Treat them as core logic unless you have verified otherwise.
- The `scripts/` directory contains helper or legacy scripts. The main launch file does not depend on them.
- `view_planning/config/orbslam_info.rviz` appears to be a legacy RViz configuration. Verify it before relying on it.
- If you remove dependencies from `CMakeLists.txt` or `package.xml`, rebuild the package immediately and check launch/runtime behavior.

## Troubleshooting

If `/best_view_point` is not published:

```text
1. Check /rtabmap/odom.
2. Check /rtabmap/odom_local_map.
3. Check that the ESDF layer is being published.
4. Check TF between world_frame and camera_frame.
5. Check that candidate-grid parameters in view_planner_params.yaml are not too restrictive.
```

If dynamic behavior looks wrong:

```text
1. Check the dynamic bbox topic.
2. Check the dynamic filter and dynamic reliability parameters.
3. Confirm marker frames match the configured world/camera frames.
```
