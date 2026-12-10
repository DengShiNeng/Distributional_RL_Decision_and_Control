cmake_minimum_required(VERSION 3.10.2 FATAL_ERROR)
project(action_planner)

# Add libtorch (modify to your own location)
list(APPEND CMAKE_PREFIX_PATH "/home/cheng/libtorch")

# Default to C++14
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

# Find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(state_msg REQUIRED)
find_package(std_msgs REQUIRED)
find_package(robot_info_msg REQUIRED)
find_package(Torch REQUIRED)

# CasADi from the local pip wheel (bundles IPOPT).
set(CASADI_PREFIX "/home/cheng/.local/lib/python3.10/site-packages/casadi" CACHE PATH "CasADi prefix")

# Include directories (modify to your own location)
include_directories(
  ${EIGEN3_INCLUDE_DIR}
  ${TORCH_INCLUDE_DIRS}
  ${CASADI_PREFIX}/include
)

# Add executable
add_executable(action_planner_node src/action_planner_node.cpp src/mpc_casadi.cpp)

# Link dependencies
ament_target_dependencies(action_planner_node
  rclcpp
  state_msg
  std_msgs
  robot_info_msg
)

target_link_libraries(action_planner_node ${TORCH_LIBRARIES} ${CASADI_PREFIX}/libcasadi.so)
target_link_options(action_planner_node PRIVATE "-Wl,-rpath,/home/cheng/libtorch/lib" "-Wl,-rpath,${CASADI_PREFIX}")

# Install the executable
install(TARGETS
  action_planner_node
  DESTINATION lib/${PROJECT_NAME}
)

# Install launch files if any
install(DIRECTORY
  launch
  DESTINATION share/${PROJECT_NAME}/
)

ament_package()
