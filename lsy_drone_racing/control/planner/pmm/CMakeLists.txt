# Builds the Python extension `_pmm` into this directory, from the binding and the sources of the
# third_party/pmm_uav_planner submodule. The upstream CMakeLists is not used because it only builds
# the demo executable and hard-codes the system Eigen path. Built by tools/setup_pmm.sh.
cmake_minimum_required(VERSION 3.15)
project(pmm_binding LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(PMM_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/pmm_uav_planner)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(yaml-cpp REQUIRED)

pybind11_add_module(_pmm
  _pmm.cpp
  ${PMM_DIR}/src/common.cpp
  ${PMM_DIR}/src/pmm_trajectory.cpp
  ${PMM_DIR}/src/pmm_trajectory3d.cpp
  ${PMM_DIR}/src/pmm_mg_trajectory3d.cpp
)
target_include_directories(_pmm PRIVATE ${PMM_DIR}/include)
target_link_libraries(_pmm PRIVATE Eigen3::Eigen yaml-cpp)
# Next to `__init__.py`, so the editable install imports it without path changes
set_target_properties(_pmm PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
