// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <random>

#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/FaceFrame.hpp"
#include "Framework/TestHelpers.hpp"
#include "Utilities/Gsl.hpp"

namespace {
using grmhd::ValenciaDivClean::BoundaryCorrections::FaceFrame_detail::FaceFrame;
using grmhd::ValenciaDivClean::BoundaryCorrections::FaceFrame_detail::
    make_face_frame;
using Matrix = std::array<std::array<double, 3>, 3>;

std::array<double, 6> packed(const Matrix& metric) {
  return {{metric[0][0], metric[0][1], metric[0][2], metric[1][1], metric[1][2],
           metric[2][2]}};
}

Matrix inverse(const Matrix& m) {
  const double det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
                     m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                     m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  Matrix result{};
  result[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / det;
  result[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / det;
  result[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / det;
  result[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / det;
  result[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / det;
  result[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / det;
  result[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / det;
  result[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / det;
  result[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / det;
  return result;
}

double determinant(const Matrix& m) {
  return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
         m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
         m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
}

// A symmetric positive definite metric, (1 + a)^T (1 + a) with a random a.
Matrix random_metric(const gsl::not_null<std::mt19937*> generator,
                     const double spread) {
  std::uniform_real_distribution<double> distribution(-spread, spread);
  Matrix a{};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      gsl::at(gsl::at(a, i), j) =
          (i == j ? 1.0 : 0.0) + distribution(*generator);
    }
  }
  Matrix metric{};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      for (size_t k = 0; k < 3; ++k) {
        gsl::at(gsl::at(metric, i), j) +=
            gsl::at(gsl::at(a, k), i) * gsl::at(gsl::at(a, k), j);
      }
    }
  }
  return metric;
}

// A covector of unit norm in `metric` along `direction`.
std::array<double, 3> unit_covector(const Matrix& metric,
                                    const std::array<double, 3>& direction) {
  const Matrix inverse_metric = inverse(metric);
  double norm_squared = 0.0;
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      norm_squared += gsl::at(gsl::at(inverse_metric, i), j) *
                      gsl::at(direction, i) * gsl::at(direction, j);
    }
  }
  std::array<double, 3> result{};
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(result, i) = gsl::at(direction, i) / std::sqrt(norm_squared);
  }
  return result;
}

// The geometry that one side of a face packages.
struct SideGeometry {
  double lapse;
  double shift_dot_normal;
  std::array<double, 6> spatial_metric;
  std::array<double, 3> normal;
};

std::optional<FaceFrame> frame_of(const SideGeometry& interior,
                                  const SideGeometry& exterior) {
  return make_face_frame(interior.lapse, exterior.lapse,
                         interior.shift_dot_normal, exterior.shift_dot_normal,
                         interior.spatial_metric, exterior.spatial_metric,
                         interior.normal, exterior.normal);
}

void check_identical(const FaceFrame& a, const FaceFrame& b) {
  CHECK(a.lapse == b.lapse);
  CHECK(a.shift_dot_normal == b.shift_dot_normal);
  CHECK(a.face_speed == b.face_speed);
  CHECK(a.sqrt_det_spatial_metric == b.sqrt_det_spatial_metric);
  for (size_t a_index = 0; a_index < 3; ++a_index) {
    for (size_t i = 0; i < 3; ++i) {
      CHECK(gsl::at(gsl::at(a.legs, a_index), i) ==
            gsl::at(gsl::at(b.legs, a_index), i));
      CHECK(gsl::at(gsl::at(a.duals, a_index), i) ==
            gsl::at(gsl::at(b.duals, a_index), i));
    }
  }
}

// A static face in flat space with Cartesian coordinates along an axis: the
// triad is the normal, the x axis (or the y axis for a normal along x), and
// their cross product, exactly.
void test_flat_axis_faces() {
  const std::array<double, 6> flat{{1.0, 0.0, 0.0, 1.0, 0.0, 1.0}};
  for (size_t axis = 0; axis < 3; ++axis) {
    for (const double orientation : {1.0, -1.0}) {
      std::array<double, 3> normal{};
      gsl::at(normal, axis) = orientation;
      const std::array<double, 3> minus_normal{
          {-normal[0], -normal[1], -normal[2]}};
      const auto frame =
          make_face_frame(1.0, 1.0, 0.0, 0.0, flat, flat, normal, minus_normal);
      REQUIRE(frame.has_value());
      CHECK(frame->lapse == 1.0);
      CHECK(frame->shift_dot_normal == 0.0);
      CHECK(frame->face_speed == 0.0);
      CHECK(frame->sqrt_det_spatial_metric == 1.0);
      std::array<double, 3> first{};
      gsl::at(first, axis == 0 ? 1 : 0) = 1.0;
      const std::array<double, 3> second{
          {normal[1] * first[2] - normal[2] * first[1],
           normal[2] * first[0] - normal[0] * first[2],
           normal[0] * first[1] - normal[1] * first[0]}};
      for (size_t i = 0; i < 3; ++i) {
        CHECK(gsl::at(frame->legs[0], i) == gsl::at(normal, i));
        CHECK(gsl::at(frame->duals[0], i) == gsl::at(normal, i));
        CHECK(gsl::at(frame->legs[1], i) == gsl::at(first, i));
        CHECK(gsl::at(frame->duals[1], i) == gsl::at(first, i));
        CHECK(gsl::at(frame->legs[2], i) == gsl::at(second, i));
        CHECK(gsl::at(frame->duals[2], i) == gsl::at(second, i));
      }
      CHECK(frame->normal_is_lexicographically_negative() ==
            (orientation < 0.0));
    }
  }
}

// On random geometry: an orthonormal triad in the averaged metric whose first
// leg is the averaged normal, right-handed, with the averaged lapse and the
// face's speed; exchanging the sides gives the reversed frame bit for bit;
// the maps between components, vectors and covectors are consistent.
void test_random_faces(const gsl::not_null<std::mt19937*> generator) {
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::uniform_real_distribution<double> symmetric(-1.0, 1.0);
  // The metric's conditioning amplifies round-off: on nearly singular metrics
  // the identities below hold to about 1e-13 (seen on 1 face in 30000). They
  // are checked to 1e-12, far below an error of the frame, and metrics with
  // det gamma < 0.04 are drawn again.
  const Approx frame_approx = Approx::custom().epsilon(1.0e-12).scale(1.0);
  for (size_t trial = 0; trial < 500; ++trial) {
    CAPTURE(trial);
    Matrix metric_int = random_metric(generator, 0.4);
    while (determinant(metric_int) < 0.04) {
      metric_int = random_metric(generator, 0.4);
    }
    // The exterior's metric differs a little, as on a face between two
    // elements whose geometry is interpolated separately.
    Matrix metric_ext = metric_int;
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = i; j < 3; ++j) {
        const double factor = 1.0 + 1.0e-3 * symmetric(*generator);
        gsl::at(gsl::at(metric_ext, i), j) *= factor;
        if (i != j) {
          gsl::at(gsl::at(metric_ext, j), i) =
              gsl::at(gsl::at(metric_ext, i), j);
        }
      }
    }
    const std::array<double, 3> direction{
        {symmetric(*generator), symmetric(*generator), symmetric(*generator)}};
    const std::array<double, 3> normal_int =
        unit_covector(metric_int, direction);
    const std::array<double, 3> exterior_direction{
        {-direction[0], -direction[1], -direction[2]}};
    const std::array<double, 3> normal_ext =
        unit_covector(metric_ext, exterior_direction);
    const double lapse_int = 0.2 + unit(*generator);
    const double lapse_ext = lapse_int * (1.0 + 1.0e-3 * symmetric(*generator));
    const double shift_int = symmetric(*generator);
    const double shift_ext =
        -shift_int * (1.0 + 1.0e-3 * symmetric(*generator));

    const SideGeometry first_side{lapse_int, shift_int, packed(metric_int),
                                  normal_int};
    const SideGeometry second_side{lapse_ext, shift_ext, packed(metric_ext),
                                   normal_ext};
    const auto frame = frame_of(first_side, second_side);
    REQUIRE(frame.has_value());
    Matrix metric{};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        gsl::at(gsl::at(metric, i), j) =
            0.5 * (gsl::at(gsl::at(metric_int, i), j) +
                   gsl::at(gsl::at(metric_ext, i), j));
      }
    }
    CHECK(frame->lapse == frame_approx(0.5 * (lapse_int + lapse_ext)));
    CHECK(frame->sqrt_det_spatial_metric ==
          frame_approx(std::sqrt(determinant(metric))));
    CHECK(frame->face_speed ==
          frame_approx(frame->shift_dot_normal / frame->lapse));
    // The first dual is the averaged normal, normalized.
    std::array<double, 3> averaged{};
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(averaged, i) =
          0.5 * (gsl::at(normal_int, i) - gsl::at(normal_ext, i));
    }
    const std::array<double, 3> expected_normal =
        unit_covector(metric, averaged);
    for (size_t i = 0; i < 3; ++i) {
      CHECK(gsl::at(frame->duals[0], i) ==
            frame_approx(gsl::at(expected_normal, i)));
    }
    // Orthonormal; the duals are the legs lowered.
    for (size_t a = 0; a < 3; ++a) {
      for (size_t b = 0; b < 3; ++b) {
        double contraction = 0.0;
        double metric_product = 0.0;
        for (size_t i = 0; i < 3; ++i) {
          contraction += gsl::at(gsl::at(frame->duals, a), i) *
                         gsl::at(gsl::at(frame->legs, b), i);
          for (size_t j = 0; j < 3; ++j) {
            metric_product += gsl::at(gsl::at(metric, i), j) *
                              gsl::at(gsl::at(frame->legs, a), i) *
                              gsl::at(gsl::at(frame->legs, b), j);
          }
        }
        CHECK(contraction == frame_approx(a == b ? 1.0 : 0.0));
        CHECK(metric_product == frame_approx(a == b ? 1.0 : 0.0));
      }
      for (size_t i = 0; i < 3; ++i) {
        double lowered = 0.0;
        for (size_t j = 0; j < 3; ++j) {
          lowered += gsl::at(gsl::at(metric, i), j) *
                     gsl::at(gsl::at(frame->legs, a), j);
        }
        CHECK(gsl::at(gsl::at(frame->duals, a), i) == frame_approx(lowered));
      }
    }
    // Right-handed: det(e_(0), e_(1), e_(2)) = 1 / sqrt(gamma).
    Matrix legs{};
    for (size_t a = 0; a < 3; ++a) {
      for (size_t i = 0; i < 3; ++i) {
        gsl::at(gsl::at(legs, i), a) = gsl::at(gsl::at(frame->legs, a), i);
      }
    }
    CHECK(determinant(legs) * frame->sqrt_det_spatial_metric ==
          frame_approx(1.0));

    // The other side's frame is the reversed one, to the last bit, and
    // exactly one of the two is the canonical orientation.
    const auto other = frame_of(second_side, first_side);
    REQUIRE(other.has_value());
    check_identical(*other, frame->reversed());
    check_identical(frame->reversed().reversed(), *frame);
    CHECK(frame->normal_is_lexicographically_negative() !=
          other->normal_is_lexicographically_negative());

    // components, vector and covector
    const std::array<double, 3> x{
        {symmetric(*generator), symmetric(*generator), symmetric(*generator)}};
    const std::array<double, 3> c{
        {symmetric(*generator), symmetric(*generator), symmetric(*generator)}};
    const std::array<double, 3> back = frame->vector(frame->components(x));
    const std::array<double, 3> v = frame->vector(c);
    const std::array<double, 3> w = frame->covector(c);
    const std::array<double, 3> components_of_v = frame->components(v);
    double covector_on_vector = 0.0;
    for (size_t i = 0; i < 3; ++i) {
      CHECK(gsl::at(back, i) == frame_approx(gsl::at(x, i)));
      CHECK(gsl::at(components_of_v, i) == frame_approx(gsl::at(c, i)));
      covector_on_vector += gsl::at(w, i) * gsl::at(v, i);
    }
    CHECK(covector_on_vector ==
          frame_approx(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]));
  }
}

// Where the frame cannot be built.
void test_not_representable() {
  const std::array<double, 6> flat{{1.0, 0.0, 0.0, 1.0, 0.0, 1.0}};
  const std::array<double, 6> singular{{1.0, 1.0, 0.0, 1.0, 0.0, 1.0}};
  const std::array<double, 6> not_finite{
      {1.0, 0.0, 0.0, std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0}};
  const std::array<double, 3> normal{{1.0, 0.0, 0.0}};
  const std::array<double, 3> minus_normal{{-1.0, 0.0, 0.0}};
  CHECK_FALSE(
      make_face_frame(0.0, 0.0, 0.0, 0.0, flat, flat, normal, minus_normal)
          .has_value());
  CHECK_FALSE(
      make_face_frame(-1.0, 0.5, 0.0, 0.0, flat, flat, normal, minus_normal)
          .has_value());
  CHECK_FALSE(make_face_frame(1.0, 1.0, 0.0, 0.0, singular, singular, normal,
                              minus_normal)
                  .has_value());
  CHECK_FALSE(make_face_frame(1.0, 1.0, 0.0, 0.0, not_finite, flat, normal,
                              minus_normal)
                  .has_value());
  // The two sides' normals cancel.
  CHECK_FALSE(make_face_frame(1.0, 1.0, 0.0, 0.0, flat, flat, normal, normal)
                  .has_value());
  CHECK_FALSE(make_face_frame(1.0, 1.0, std::numeric_limits<double>::infinity(),
                              0.0, flat, flat, normal, minus_normal)
                  .has_value());
}
}  // namespace

SPECTRE_TEST_CASE("Unit.GrMhd.ValenciaDivClean.BoundaryCorrections.FaceFrame",
                  "[Unit][GrMhd]") {
  MAKE_GENERATOR(generator);
  test_flat_axis_faces();
  test_random_faces(make_not_null(&generator));
  test_not_representable();
}
