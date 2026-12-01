#!/usr/bin/env bash
# Builds the PMM planner's Python extension lsy_drone_racing/control/planner/pmm/_pmm on activation
# of the env. The build is incremental, so changed sources are rebuilt and an unchanged build takes a
# moment.
set -eo pipefail

if [ -z "$PIXI_PROJECT_ROOT" ]; then
    echo "[Setup PMM] Not running inside a Pixi environment; skipping setup_pmm.sh"
    exit 0
fi

PMM_DIR="${PIXI_PROJECT_ROOT}/third_party/pmm_uav_planner"
BINDING_DIR="${PIXI_PROJECT_ROOT}/lsy_drone_racing/control/planner/pmm"

if [ ! -f "${PMM_DIR}/src/pmm_mg_trajectory3d.cpp" ]; then
  echo "[Setup PMM] Fetching the pmm_uav_planner submodule..."
  git -C "${PIXI_PROJECT_ROOT}" submodule update --init third_party/pmm_uav_planner
fi

if [ ! -f "${BINDING_DIR}/build/CMakeCache.txt" ]; then
  cmake -S "${BINDING_DIR}" -B "${BINDING_DIR}/build" -DCMAKE_PREFIX_PATH="${CONDA_PREFIX}" \
    -DPython_EXECUTABLE="$(which python)" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
    > /dev/null
fi
cmake --build "${BINDING_DIR}/build" -j"$(nproc)" > /dev/null

echo "[Setup PMM] PMM planner is ready!"
