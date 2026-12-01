// Python binding of the PMM minimum-time trajectory planner (third_party/pmm_uav_planner).
//
// Kept thin on purpose: argument conversion, the planner's global state and its console output
// are handled here, defaults and documentation live in the Python module `__init__.py`.

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <streambuf>
#include <vector>

#include "common.hpp"
#include "pmm_mg_trajectory3d.hpp"

namespace py = pybind11;
using pmm::PMM_MG_Trajectory3D;
using pmm::Scalar;
using pmm::Vector;

namespace {

// Discards everything written to std::cout while alive. The planner prints in several places even
// with debug off, which would end up in the controller's console output.
class SilencedStdout {
 public:
  explicit SilencedStdout(bool active) : old_(active ? std::cout.rdbuf(&null_) : nullptr) {}
  ~SilencedStdout() {
    if (old_ != nullptr) std::cout.rdbuf(old_);
  }
  SilencedStdout(const SilencedStdout&) = delete;
  SilencedStdout& operator=(const SilencedStdout&) = delete;

 private:
  struct NullBuffer : std::streambuf {
    int overflow(int c) override { return c; }
  };
  NullBuffer null_;  // declared before old_, so it exists when old_ is initialized
  std::streambuf* old_;
};

std::vector<Vector<3>> to_points(const py::array_t<Scalar, py::array::c_style | py::array::forcecast>& a,
                                 const char* name) {
  if (a.ndim() != 2 || a.shape(1) != 3) {
    throw std::invalid_argument(std::string(name) + " must have shape (N, 3)");
  }
  auto r = a.unchecked<2>();
  std::vector<Vector<3>> points(r.shape(0));
  for (py::ssize_t i = 0; i < r.shape(0); i++) points[i] = Vector<3>(r(i, 0), r(i, 1), r(i, 2));
  return points;
}

py::array_t<Scalar> to_array(const std::vector<Vector<3>>& points) {
  py::array_t<Scalar> a({static_cast<py::ssize_t>(points.size()), static_cast<py::ssize_t>(3)});
  auto w = a.mutable_unchecked<2>();
  for (size_t i = 0; i < points.size(); i++)
    for (int j = 0; j < 3; j++) w(i, j) = points[i](j);
  return a;
}

std::shared_ptr<PMM_MG_Trajectory3D> plan(
    const py::array_t<Scalar, py::array::c_style | py::array::forcecast>& waypoints,
    const Vector<3>& start_vel, const Vector<3>& end_vel, Scalar max_acc_norm, Scalar max_vel_norm,
    Scalar gravity, const Vector<3>& drag_coeffs, bool use_drag, Scalar dT_precision,
    int gd_max_iter, Scalar gd_alpha, Scalar gd_alpha_red_fctr, Scalar gd_alpha_min_thr,
    int td_max_iter, Scalar td_acc_precision, bool second_round, int gd_max_iter_2nd,
    Scalar gd_alpha_2nd, Scalar gd_alpha_red_fctr_2nd, Scalar gd_alpha_min_thr_2nd, bool verbose) {
  std::vector<Vector<3>> points = to_points(waypoints, "waypoints");
  if (points.size() < 2) throw std::invalid_argument("at least two waypoints are needed");

  // The planner reads gravity and drag from globals: set them on every call, so no value leaks
  // from one call into the next. Drag coefficients are positive, the matrix holds their negation.
  pmm::G = gravity;
  pmm::GVEC = Vector<3>(0, 0, -gravity);
  pmm::D_coeffs = -drag_coeffs.asDiagonal().toDenseMatrix();

  std::shared_ptr<PMM_MG_Trajectory3D> trajectory;
  {
    SilencedStdout silence(!verbose);
    trajectory = std::make_shared<PMM_MG_Trajectory3D>(
        points, start_vel, end_vel, max_acc_norm, max_vel_norm, dT_precision, gd_max_iter,
        gd_alpha, gd_alpha_red_fctr, gd_alpha_min_thr, td_max_iter, td_acc_precision,
        second_round, gd_max_iter_2nd, gd_alpha_2nd, gd_alpha_red_fctr_2nd, gd_alpha_min_thr_2nd,
        use_drag, verbose);
  }
  if (!trajectory->_exists || !std::isfinite(trajectory->duration())) {
    throw std::runtime_error("the PMM planner found no feasible trajectory");
  }
  return trajectory;
}

py::tuple sample(PMM_MG_Trajectory3D& trajectory, Scalar dt, bool verbose) {
  if (!(dt > 0)) throw std::invalid_argument("dt must be positive");
  SilencedStdout silence(!verbose);
  auto [t, p, v, a] = trajectory.get_sampled_trajectory(dt);
  if (t.empty()) throw std::runtime_error("the trajectory could not be sampled");
  py::array_t<Scalar> t_out(static_cast<py::ssize_t>(t.size()));
  std::copy(t.begin(), t.end(), t_out.mutable_data());
  return py::make_tuple(t_out, to_array(p), to_array(v), to_array(a));
}

}  // namespace

PYBIND11_MODULE(_pmm, m) {
  m.doc() = "Binding of the PMM minimum-time trajectory planner, see the `pmm` package.";

  py::class_<PMM_MG_Trajectory3D, std::shared_ptr<PMM_MG_Trajectory3D>>(m, "Trajectory")
      .def_property_readonly("duration", &PMM_MG_Trajectory3D::duration)
      .def("sample", &sample, py::arg("dt"), py::arg("verbose") = false)
      .def("waypoint_velocities",
           [](PMM_MG_Trajectory3D& tr) { return to_array(tr.get_current_velocities()); })
      .def("waypoint_positions",
           [](PMM_MG_Trajectory3D& tr) { return to_array(tr.get_current_positions()); });

  m.def("plan", &plan, py::arg("waypoints"), py::arg("start_vel"), py::arg("end_vel"),
        py::arg("max_acc_norm"), py::arg("max_vel_norm"), py::arg("gravity"),
        py::arg("drag_coeffs"), py::arg("use_drag"), py::arg("dT_precision"),
        py::arg("gd_max_iter"), py::arg("gd_alpha"), py::arg("gd_alpha_red_fctr"),
        py::arg("gd_alpha_min_thr"), py::arg("td_max_iter"), py::arg("td_acc_precision"),
        py::arg("second_round"), py::arg("gd_max_iter_2nd"), py::arg("gd_alpha_2nd"),
        py::arg("gd_alpha_red_fctr_2nd"), py::arg("gd_alpha_min_thr_2nd"), py::arg("verbose"));
}
