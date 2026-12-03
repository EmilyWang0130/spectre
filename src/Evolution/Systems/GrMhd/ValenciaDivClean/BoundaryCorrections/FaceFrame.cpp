// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/FaceFrame.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>

#include "Utilities/Gsl.hpp"

namespace grmhd::ValenciaDivClean::BoundaryCorrections::FaceFrame_detail {
namespace {
// The position of (i, j) in the storage (xx, xy, xz, yy, yz, zz).
constexpr std::array<std::array<size_t, 3>, 3> symmetric_index{
    {{{0, 1, 2}}, {{1, 3, 4}}, {{2, 4, 5}}}};

bool all_finite(const std::array<double, 3>& values) {
  return std::isfinite(values[0]) and std::isfinite(values[1]) and
         std::isfinite(values[2]);
}
}  // namespace

std::array<double, 3> FaceFrame::components(
    const std::array<double, 3>& vector) const {
  std::array<double, 3> result{};
  for (size_t a = 0; a < 3; ++a) {
    gsl::at(result, a) = gsl::at(duals, a)[0] * vector[0] +
                         gsl::at(duals, a)[1] * vector[1] +
                         gsl::at(duals, a)[2] * vector[2];
  }
  return result;
}

std::array<double, 3> FaceFrame::vector(
    const std::array<double, 3>& components) const {
  std::array<double, 3> result{};
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(result, i) = components[0] * gsl::at(legs[0], i) +
                         components[1] * gsl::at(legs[1], i) +
                         components[2] * gsl::at(legs[2], i);
  }
  return result;
}

std::array<double, 3> FaceFrame::covector(
    const std::array<double, 3>& components) const {
  std::array<double, 3> result{};
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(result, i) = components[0] * gsl::at(duals[0], i) +
                         components[1] * gsl::at(duals[1], i) +
                         components[2] * gsl::at(duals[2], i);
  }
  return result;
}

FaceFrame FaceFrame::reversed() const {
  FaceFrame result = *this;
  result.shift_dot_normal = -shift_dot_normal;
  result.face_speed = -face_speed;
  for (const size_t a : {size_t{0}, size_t{2}}) {
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(gsl::at(result.legs, a), i) = -gsl::at(gsl::at(legs, a), i);
      gsl::at(gsl::at(result.duals, a), i) = -gsl::at(gsl::at(duals, a), i);
    }
  }
  return result;
}

bool FaceFrame::normal_is_lexicographically_negative() const {
  const std::array<double, 3>& normal = duals[0];
  return normal[0] < 0.0 or
         (normal[0] == 0.0 and
          (normal[1] < 0.0 or (normal[1] == 0.0 and normal[2] < 0.0)));
}

std::optional<FaceFrame> make_face_frame(
    const double lapse_interior, const double lapse_exterior,
    const double shift_dot_normal_interior,
    const double shift_dot_normal_exterior,
    const std::array<double, 6>& spatial_metric_interior,
    const std::array<double, 6>& spatial_metric_exterior,
    const std::array<double, 3>& normal_interior,
    const std::array<double, 3>& normal_exterior) {
  // Every average below is symmetric or antisymmetric in the two sides to
  // the last bit, (a + b) / 2 or (a - b) / 2, so that exchanging the sides
  // gives the reversed frame exactly.
  const double lapse = 0.5 * (lapse_interior + lapse_exterior);
  if (not std::isfinite(lapse) or lapse <= 0.0) {
    return std::nullopt;
  }
  std::array<std::array<double, 3>, 3> metric{};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      const size_t k = gsl::at(gsl::at(symmetric_index, i), j);
      gsl::at(gsl::at(metric, i), j) =
          0.5 * (gsl::at(spatial_metric_interior, k) +
                 gsl::at(spatial_metric_exterior, k));
    }
  }
  const auto& g = metric;
  // The inverse metric from the cofactors of the symmetric matrix.
  const double c00 = g[1][1] * g[2][2] - g[1][2] * g[1][2];
  const double c01 = g[0][2] * g[1][2] - g[0][1] * g[2][2];
  const double c02 = g[0][1] * g[1][2] - g[0][2] * g[1][1];
  const double c11 = g[0][0] * g[2][2] - g[0][2] * g[0][2];
  const double c12 = g[0][1] * g[0][2] - g[0][0] * g[1][2];
  const double c22 = g[0][0] * g[1][1] - g[0][1] * g[0][1];
  const double determinant = g[0][0] * c00 + g[0][1] * c01 + g[0][2] * c02;
  if (not std::isfinite(determinant) or determinant <= 0.0) {
    return std::nullopt;
  }
  const double inverse_determinant = 1.0 / determinant;
  const std::array<std::array<double, 3>, 3> inverse_metric{
      {{{c00 * inverse_determinant, c01 * inverse_determinant,
         c02 * inverse_determinant}},
       {{c01 * inverse_determinant, c11 * inverse_determinant,
         c12 * inverse_determinant}},
       {{c02 * inverse_determinant, c12 * inverse_determinant,
         c22 * inverse_determinant}}}};

  std::array<double, 3> normal{};
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(normal, i) =
        0.5 * (gsl::at(normal_interior, i) - gsl::at(normal_exterior, i));
  }
  double norm_squared = 0.0;
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      norm_squared += gsl::at(gsl::at(inverse_metric, i), j) *
                      gsl::at(normal, i) * gsl::at(normal, j);
    }
  }
  if (not std::isfinite(norm_squared) or norm_squared <= 0.0) {
    return std::nullopt;
  }
  const double inverse_norm = 1.0 / std::sqrt(norm_squared);
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(normal, i) *= inverse_norm;
  }

  FaceFrame frame{};
  frame.lapse = lapse;
  // Each side's normal shift is linear in its own normal: it is averaged
  // like the normal and scaled by the same factor.
  frame.shift_dot_normal =
      0.5 * (shift_dot_normal_interior - shift_dot_normal_exterior) *
      inverse_norm;
  frame.face_speed = frame.shift_dot_normal / lapse;
  frame.sqrt_det_spatial_metric = std::sqrt(determinant);

  // e^(0)_i = n_i and e_(0)^i = gamma^{ij} n_j
  frame.duals[0] = normal;
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(frame.legs[0], i) = gsl::at(inverse_metric, i)[0] * normal[0] +
                                gsl::at(inverse_metric, i)[1] * normal[1] +
                                gsl::at(inverse_metric, i)[2] * normal[2];
  }
  // e_(1): the part of a coordinate axis orthogonal to e_(0), normalized: the
  // x axis unless the normal is within a cosine of 0.9 of it, else the y
  // axis. For the axis k the metric product with e_(0) is n_k, and the
  // squared norm of the orthogonal part is gamma_kk - n_k^2.
  const size_t axis =
      std::abs(normal[0]) < 0.9 * std::sqrt(g[0][0]) ? size_t{0} : size_t{1};
  const double axis_norm_squared =
      gsl::at(gsl::at(g, axis), axis) -
      gsl::at(normal, axis) * gsl::at(normal, axis);
  if (not std::isfinite(axis_norm_squared) or axis_norm_squared <= 0.0) {
    return std::nullopt;
  }
  const double inverse_axis_norm = 1.0 / std::sqrt(axis_norm_squared);
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(frame.legs[1], i) =
        ((i == axis ? 1.0 : 0.0) -
         gsl::at(normal, axis) * gsl::at(frame.legs[0], i)) *
        inverse_axis_norm;
  }
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(frame.duals[1], i) = gsl::at(g, i)[0] * frame.legs[1][0] +
                                 gsl::at(g, i)[1] * frame.legs[1][1] +
                                 gsl::at(g, i)[2] * frame.legs[1][2];
  }
  // e^(2)_l = sqrt(gamma) epsilon_{ljk} e_(0)^j e_(1)^k, the cross product in
  // the metric (a covector of unit norm), and e_(2)^i = gamma^{il} e^(2)_l.
  const auto& e0 = frame.legs[0];
  const auto& e1 = frame.legs[1];
  const double sqrt_det = frame.sqrt_det_spatial_metric;
  frame.duals[2] = {{sqrt_det * (e0[1] * e1[2] - e0[2] * e1[1]),
                     sqrt_det * (e0[2] * e1[0] - e0[0] * e1[2]),
                     sqrt_det * (e0[0] * e1[1] - e0[1] * e1[0])}};
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(frame.legs[2], i) =
        gsl::at(inverse_metric, i)[0] * frame.duals[2][0] +
        gsl::at(inverse_metric, i)[1] * frame.duals[2][1] +
        gsl::at(inverse_metric, i)[2] * frame.duals[2][2];
  }
  for (size_t a = 0; a < 3; ++a) {
    if (not(all_finite(gsl::at(frame.legs, a)) and
            all_finite(gsl::at(frame.duals, a)))) {
      return std::nullopt;
    }
  }
  if (not std::isfinite(frame.face_speed)) {
    return std::nullopt;
  }
  return frame;
}
}  // namespace grmhd::ValenciaDivClean::BoundaryCorrections::FaceFrame_detail
