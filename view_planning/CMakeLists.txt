cmake_minimum_required(VERSION 2.8.3)

# set (pcl_DIR "/usr/local/include/pcl-1.11/pcl")
# set (octomap_DIR "/home/nrsl/MyApps/octomap-1.7.2/lib/cmake/octomap")

project(view_planning)
# set (CMAKE_CXX_STANDARD 11)
add_compile_options(-std=c++14)

find_package(octomap 1.7 REQUIRED)

# find_package(pcl 1.11 REQUIRED)

find_package(catkin REQUIRED COMPONENTS
  cv_bridge
  geometry_msgs
  nav_msgs
  octomap
  octomap_msgs
  octomap_ros
  pcl_conversions
  sensor_msgs
  pcl_ros
  roscpp
  rospy
  rtabmap_msgs
  std_msgs
  tf
  trajectory_msgs
  visualization_msgs
  voxblox_ros
  voxblox 
)
find_package(PCL REQUIRED QUIET COMPONENTS common sample_consensus io segmentation filters kdtree)
catkin_package(
  INCLUDE_DIRS include
  LIBRARIES view_planning
  CATKIN_DEPENDS cv_bridge geometry_msgs nav_msgs octomap_msgs octomap_ros pcl_conversions pcl_ros roscpp rospy rtabmap_msgs sensor_msgs std_msgs tf trajectory_msgs visualization_msgs
  voxblox voxblox_ros
  # DEPENDS octomap PCL
)

include_directories(
  ${PROJECT_SOURCE_DIR}/include
  ${catkin_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
  ${OCTOMAP_INCLUDE_DIRS}
  # ${Boost_INCLUDE_DIR}
  # ${PROJECT_SOURCE_DIR}/../../octomap_genarator_direct/include/octomap_genarator_direct
)

link_libraries(${OCTOMAP_LIBRARIES} )

set(VIEW_PLANNING_NODE_SRCS
  src/dynamic_feature_filter.cpp
  src/esdf_query_voxblox.cpp
  src/igo_planner.cpp
  src/infomation_cal.cpp
  src/view_planning.cpp
)

ADD_EXECUTABLE(${PROJECT_NAME}_node ${VIEW_PLANNING_NODE_SRCS})

target_link_libraries(${PROJECT_NAME}_node
   ${catkin_LIBRARIES}
   ${PCL_LIBRARIES}
   ${OCTOMAP_LIBRARIES}
)

catkin_install_python(PROGRAMS
  scripts/yolo26_rosbag_test.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
