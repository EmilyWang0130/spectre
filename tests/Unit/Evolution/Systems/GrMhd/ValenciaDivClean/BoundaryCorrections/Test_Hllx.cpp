// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <optional>
#include <random>
#include <string>
#include <utility>

#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Tensor/EagerMath/DeterminantAndInverse.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Evolution/BoundaryCorrection.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/Hllx.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/HllxKernel.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/SpecialRelativisticMhd.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/ConservativeFromPrimitive.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Fluxes.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/System.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "Framework/TestCreation.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/Evolution/DiscontinuousGalerkin/BoundaryCorrections.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/EquationOfState.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/IdealFluid.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/ErrorHandling/FloatingPointExceptions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Literals.hpp"
#include "Utilities/TMPL.hpp"

// The routine around the kernel is Hlld's (FaceRoutine.hpp), tested in
// Test_Hlld.cpp; the face helpers below are those of that test. Here the
// routine runs with the HLLx kernel: the flux of the kernel on flat faces,
// the two paths through the frame on curved ones (the lapse rescaling and
// Minkowski space in linear coordinates), the antisymmetry, and the
// field-aligned branch reached through the class.

namespace {
namespace helpers = TestHelpers::evolution::dg;
namespace srmhd = grmhd::ValenciaDivClean::SpecialRelativisticMhd_detail;
namespace hllx =
    grmhd::ValenciaDivClean::BoundaryCorrections::HllxKernel_detail;
using Hllx = grmhd::ValenciaDivClean::BoundaryCorrections::Hllx;
namespace Tags = grmhd::ValenciaDivClean::Tags;
using Matrix = std::array<std::array<double, 3>, 3>;

constexpr double adiabatic_index = 5.0 / 3.0;

using PackageData = Variables<Hllx::dg_package_field_tags>;
using Corrections =
    Variables<tmpl::list<Tags::TildeD, Tags::TildeYe, Tags::TildeTau,
                         Tags::TildeS<Frame::Inertial>,
                         Tags::TildeB<Frame::Inertial>, Tags::TildePhi>>;

// The geometry of one side of a face, the same at every point of it.
struct Geometry {
  double lapse = 1.0;
  std::array<double, 3> shift{};
  Matrix metric{{{{1.0, 0.0, 0.0}}, {{0.0, 1.0, 0.0}}, {{0.0, 0.0, 1.0}}}};
  // The mesh velocity; zero is a static mesh.
  std::array<double, 3> mesh_velocity{};
};

// One side of a face: random primitive variables of the ideal gas, the
// geometry, and the conserved variables and fluxes that belong to them.
struct FaceSide {
  Geometry geometry{};
  Scalar<DataVector> rest_mass_density{};
  Scalar<DataVector> electron_fraction{};
  Scalar<DataVector> temperature{};
  Scalar<DataVector> specific_internal_energy{};
  Scalar<DataVector> pressure{};
  Scalar<DataVector> lorentz_factor{};
  tnsr::I<DataVector, 3, Frame::Inertial> spatial_velocity{};
  tnsr::I<DataVector, 3, Frame::Inertial> magnetic_field{};
  Scalar<DataVector> divergence_cleaning_field{};
  Scalar<DataVector> lapse{};
  tnsr::I<DataVector, 3, Frame::Inertial> shift{};
  tnsr::ii<DataVector, 3, Frame::Inertial> spatial_metric{};
  tnsr::II<DataVector, 3, Frame::Inertial> inverse_spatial_metric{};
  tnsr::i<DataVector, 3, Frame::Inertial> spatial_velocity_one_form{};
  Scalar<DataVector> tilde_d{};
  Scalar<DataVector> tilde_ye{};
  Scalar<DataVector> tilde_tau{};
  tnsr::i<DataVector, 3, Frame::Inertial> tilde_s{};
  tnsr::I<DataVector, 3, Frame::Inertial> tilde_b{};
  Scalar<DataVector> tilde_phi{};
  tnsr::I<DataVector, 3, Frame::Inertial> flux_tilde_d{};
  tnsr::I<DataVector, 3, Frame::Inertial> flux_tilde_ye{};
  tnsr::I<DataVector, 3, Frame::Inertial> flux_tilde_tau{};
  tnsr::Ij<DataVector, 3, Frame::Inertial> flux_tilde_s{};
  tnsr::IJ<DataVector, 3, Frame::Inertial> flux_tilde_b{};
  tnsr::I<DataVector, 3, Frame::Inertial> flux_tilde_phi{};
};

bool is_moving(const Geometry& geometry) {
  return geometry.mesh_velocity != std::array<double, 3>{};
}

// Fill the geometry, the conserved variables and the fluxes from the
// geometry and the primitive variables. On a moving mesh the fluxes are
// shifted by -v_g U, as SpECTRE hands them to the boundary correction.
void complete(const gsl::not_null<FaceSide*> side) {
  const size_t num_points = get(side->rest_mass_density).size();
  const Geometry& geometry = side->geometry;
  side->lapse = Scalar<DataVector>{num_points, geometry.lapse};
  side->shift = tnsr::I<DataVector, 3, Frame::Inertial>{num_points, 0.0};
  side->spatial_metric =
      tnsr::ii<DataVector, 3, Frame::Inertial>{num_points, 0.0};
  for (size_t i = 0; i < 3; ++i) {
    side->shift.get(i) = gsl::at(geometry.shift, i);
    for (size_t j = i; j < 3; ++j) {
      side->spatial_metric.get(i, j) = gsl::at(gsl::at(geometry.metric, i), j);
    }
  }
  const auto [det, inverse_spatial_metric] =
      determinant_and_inverse(side->spatial_metric);
  side->inverse_spatial_metric = inverse_spatial_metric;
  const Scalar<DataVector> sqrt_det_spatial_metric{sqrt(get(det))};
  side->spatial_velocity_one_form =
      tnsr::i<DataVector, 3, Frame::Inertial>{num_points, 0.0};
  DataVector v_squared{num_points, 0.0};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      side->spatial_velocity_one_form.get(i) +=
          side->spatial_metric.get(i, j) * side->spatial_velocity.get(j);
    }
  }
  for (size_t i = 0; i < 3; ++i) {
    v_squared +=
        side->spatial_velocity.get(i) * side->spatial_velocity_one_form.get(i);
  }
  get(side->lorentz_factor) = 1.0 / sqrt(1.0 - v_squared);
  grmhd::ValenciaDivClean::ConservativeFromPrimitive::apply(
      make_not_null(&side->tilde_d), make_not_null(&side->tilde_ye),
      make_not_null(&side->tilde_tau), make_not_null(&side->tilde_s),
      make_not_null(&side->tilde_b), make_not_null(&side->tilde_phi),
      side->rest_mass_density, side->electron_fraction,
      side->specific_internal_energy, side->pressure, side->spatial_velocity,
      side->lorentz_factor, side->magnetic_field, sqrt_det_spatial_metric,
      side->spatial_metric, side->divergence_cleaning_field);
  grmhd::ValenciaDivClean::ComputeFluxes::apply(
      make_not_null(&side->flux_tilde_d), make_not_null(&side->flux_tilde_ye),
      make_not_null(&side->flux_tilde_tau), make_not_null(&side->flux_tilde_s),
      make_not_null(&side->flux_tilde_b), make_not_null(&side->flux_tilde_phi),
      side->tilde_d, side->tilde_ye, side->tilde_tau, side->tilde_s,
      side->tilde_b, side->tilde_phi, side->lapse, side->shift,
      sqrt_det_spatial_metric, side->spatial_metric,
      side->inverse_spatial_metric, side->pressure, side->spatial_velocity,
      side->lorentz_factor, side->magnetic_field);
  if (is_moving(geometry)) {
    for (size_t i = 0; i < 3; ++i) {
      const double v_g = gsl::at(geometry.mesh_velocity, i);
      side->flux_tilde_d.get(i) -= v_g * get(side->tilde_d);
      side->flux_tilde_ye.get(i) -= v_g * get(side->tilde_ye);
      side->flux_tilde_tau.get(i) -= v_g * get(side->tilde_tau);
      side->flux_tilde_phi.get(i) -= v_g * get(side->tilde_phi);
      for (size_t j = 0; j < 3; ++j) {
        side->flux_tilde_s.get(i, j) -= v_g * side->tilde_s.get(j);
        side->flux_tilde_b.get(i, j) -= v_g * side->tilde_b.get(j);
      }
    }
  }
}

// Random primitive variables in the given geometry, with a speed below 0.9.
FaceSide random_side(const gsl::not_null<std::mt19937*> generator,
                     const size_t num_points,
                     const Geometry& geometry = Geometry{}) {
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::uniform_real_distribution<double> symmetric(-1.0, 1.0);
  FaceSide side{};
  side.geometry = geometry;
  const auto scalar = [&num_points]() {
    return Scalar<DataVector>{num_points, 0.0};
  };
  side.rest_mass_density = scalar();
  side.electron_fraction = scalar();
  side.temperature = scalar();
  side.specific_internal_energy = scalar();
  side.pressure = scalar();
  side.lorentz_factor = scalar();
  side.divergence_cleaning_field = scalar();
  side.spatial_velocity =
      tnsr::I<DataVector, 3, Frame::Inertial>{num_points, 0.0};
  side.magnetic_field =
      tnsr::I<DataVector, 3, Frame::Inertial>{num_points, 0.0};
  for (size_t pt = 0; pt < num_points; ++pt) {
    get(side.rest_mass_density)[pt] = 0.5 + unit(*generator);
    get(side.electron_fraction)[pt] = 0.1 + 0.4 * unit(*generator);
    // the ideal gas: epsilon = T / (Gamma - 1) and p = rho T
    get(side.temperature)[pt] = 0.1 + 0.4 * unit(*generator);
    get(side.specific_internal_energy)[pt] =
        get(side.temperature)[pt] / (adiabatic_index - 1.0);
    get(side.pressure)[pt] =
        get(side.rest_mass_density)[pt] * get(side.temperature)[pt];
    get(side.divergence_cleaning_field)[pt] = 0.1 * symmetric(*generator);
    for (size_t i = 0; i < 3; ++i) {
      side.spatial_velocity.get(i)[pt] = 0.3 * symmetric(*generator);
      side.magnetic_field.get(i)[pt] = symmetric(*generator);
    }
    double speed_squared = 0.0;
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        speed_squared += gsl::at(gsl::at(geometry.metric, i), j) *
                         side.spatial_velocity.get(i)[pt] *
                         side.spatial_velocity.get(j)[pt];
      }
    }
    if (speed_squared > square(0.9)) {
      for (size_t i = 0; i < 3; ++i) {
        side.spatial_velocity.get(i)[pt] *= 0.9 / std::sqrt(speed_squared);
      }
    }
  }
  complete(make_not_null(&side));
  return side;
}

template <typename... PackageTags>
void package(
    const gsl::not_null<Variables<tmpl::list<PackageTags...>>*> packaged,
    const Hllx& correction, const FaceSide& side,
    const tnsr::i<DataVector, 3, Frame::Inertial>& normal_covector) {
  const auto equation_of_state =
      EquationsOfState::IdealFluid<true>{adiabatic_index}.promote_to_3d_eos();
  const size_t num_points = get<0>(normal_covector).size();
  tnsr::I<DataVector, 3, Frame::Inertial> normal_vector{num_points, 0.0};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      normal_vector.get(i) +=
          side.inverse_spatial_metric.get(i, j) * normal_covector.get(j);
    }
  }
  std::optional<tnsr::I<DataVector, 3, Frame::Inertial>> mesh_velocity{};
  std::optional<Scalar<DataVector>> normal_dot_mesh_velocity{};
  if (is_moving(side.geometry)) {
    mesh_velocity = tnsr::I<DataVector, 3, Frame::Inertial>{num_points, 0.0};
    normal_dot_mesh_velocity = Scalar<DataVector>{num_points, 0.0};
    for (size_t i = 0; i < 3; ++i) {
      mesh_velocity->get(i) = gsl::at(side.geometry.mesh_velocity, i);
      get(*normal_dot_mesh_velocity) +=
          gsl::at(side.geometry.mesh_velocity, i) * normal_covector.get(i);
    }
  }
  correction.dg_package_data(
      make_not_null(&get<PackageTags>(*packaged))..., side.tilde_d,
      side.tilde_ye, side.tilde_tau, side.tilde_s, side.tilde_b, side.tilde_phi,
      side.flux_tilde_d, side.flux_tilde_ye, side.flux_tilde_tau,
      side.flux_tilde_s, side.flux_tilde_b, side.flux_tilde_phi, side.lapse,
      side.shift, side.spatial_velocity_one_form, side.spatial_metric,
      side.rest_mass_density, side.electron_fraction, side.temperature,
      side.spatial_velocity, normal_covector, normal_vector, mesh_velocity,
      normal_dot_mesh_velocity, *equation_of_state);
}

template <typename... PackageTags>
Corrections boundary_terms(
    const Hllx& correction,
    const Variables<tmpl::list<PackageTags...>>& interior,
    const Variables<tmpl::list<PackageTags...>>& exterior,
    const dg::Formulation formulation) {
  Corrections result{interior.number_of_grid_points()};
  correction.dg_boundary_terms(
      make_not_null(&get<Tags::TildeD>(result)),
      make_not_null(&get<Tags::TildeYe>(result)),
      make_not_null(&get<Tags::TildeTau>(result)),
      make_not_null(&get<Tags::TildeS<Frame::Inertial>>(result)),
      make_not_null(&get<Tags::TildeB<Frame::Inertial>>(result)),
      make_not_null(&get<Tags::TildePhi>(result)),
      get<PackageTags>(interior)..., get<PackageTags>(exterior)...,
      formulation);
  return result;
}

tnsr::i<DataVector, 3, Frame::Inertial> negated(
    const tnsr::i<DataVector, 3, Frame::Inertial>& covector) {
  auto result = covector;
  for (size_t i = 0; i < 3; ++i) {
    result.get(i) *= -1.0;
  }
  return result;
}

// The boundary correction of the interior from the two sides of a face with
// the interior's outward normal covector `normal`.
Corrections solve(const Hllx& correction, const FaceSide& interior,
                  const FaceSide& exterior,
                  const tnsr::i<DataVector, 3, Frame::Inertial>& normal,
                  const dg::Formulation formulation) {
  const size_t num_points = get<0>(normal).size();
  PackageData packaged_interior{num_points};
  PackageData packaged_exterior{num_points};
  package(make_not_null(&packaged_interior), correction, interior, normal);
  package(make_not_null(&packaged_exterior), correction, exterior,
          negated(normal));
  return boundary_terms(correction, packaged_interior, packaged_exterior,
                        formulation);
}

// The ten corrections at a point: D, Ye, tau, S_i, B^i, Phi.
using Values = std::array<double, 10>;

Values values(const Corrections& corrections, const size_t pt) {
  return {{get(get<Tags::TildeD>(corrections))[pt],
           get(get<Tags::TildeYe>(corrections))[pt],
           get(get<Tags::TildeTau>(corrections))[pt],
           get<Tags::TildeS<Frame::Inertial>>(corrections).get(0)[pt],
           get<Tags::TildeS<Frame::Inertial>>(corrections).get(1)[pt],
           get<Tags::TildeS<Frame::Inertial>>(corrections).get(2)[pt],
           get<Tags::TildeB<Frame::Inertial>>(corrections).get(0)[pt],
           get<Tags::TildeB<Frame::Inertial>>(corrections).get(1)[pt],
           get<Tags::TildeB<Frame::Inertial>>(corrections).get(2)[pt],
           get(get<Tags::TildePhi>(corrections))[pt]}};
}

// The interior's packaged normal fluxes at a point, in the same order.
Values normal_fluxes(const PackageData& packaged, const size_t pt) {
  return {
      {get(get<::Tags::NormalDotFlux<Tags::TildeD>>(packaged))[pt],
       get(get<::Tags::NormalDotFlux<Tags::TildeYe>>(packaged))[pt],
       get(get<::Tags::NormalDotFlux<Tags::TildeTau>>(packaged))[pt],
       get<::Tags::NormalDotFlux<Tags::TildeS<Frame::Inertial>>>(packaged).get(
           0)[pt],
       get<::Tags::NormalDotFlux<Tags::TildeS<Frame::Inertial>>>(packaged).get(
           1)[pt],
       get<::Tags::NormalDotFlux<Tags::TildeS<Frame::Inertial>>>(packaged).get(
           2)[pt],
       get<::Tags::NormalDotFlux<Tags::TildeB<Frame::Inertial>>>(packaged).get(
           0)[pt],
       get<::Tags::NormalDotFlux<Tags::TildeB<Frame::Inertial>>>(packaged).get(
           1)[pt],
       get<::Tags::NormalDotFlux<Tags::TildeB<Frame::Inertial>>>(packaged).get(
           2)[pt],
       get(get<::Tags::NormalDotFlux<Tags::TildePhi>>(packaged))[pt]}};
}

double largest_magnitude(const Values& v) {
  double result = 0.0;
  for (const double x : v) {
    result = std::max(result, std::abs(x));
  }
  return result;
}

void check_close(const Values& a, const Values& b, const double tolerance,
                 const std::string& what) {
  CAPTURE(what);
  const double scale =
      std::max({1.0, largest_magnitude(a), largest_magnitude(b)});
  for (size_t k = 0; k < a.size(); ++k) {
    CAPTURE(k);
    CAPTURE(gsl::at(a, k));
    CAPTURE(gsl::at(b, k));
    CHECK(std::abs(gsl::at(a, k) - gsl::at(b, k)) <= tolerance * scale);
  }
}

// The largest difference of `a` and `b` over the scale of check_close.
double difference(const Values& a, const Values& b) {
  const double scale =
      std::max({1.0, largest_magnitude(a), largest_magnitude(b)});
  double result = 0.0;
  for (size_t k = 0; k < a.size(); ++k) {
    result = std::max(result, std::abs(gsl::at(a, k) - gsl::at(b, k)) / scale);
  }
  return result;
}

// Unit normals in flat space: the six along the axes, where the choice of
// the orientation meets components that are exactly zero, and random ones.
tnsr::i<DataVector, 3, Frame::Inertial> some_normal(
    const gsl::not_null<std::mt19937*> generator, const size_t num_points,
    const size_t which) {
  std::uniform_real_distribution<double> symmetric(-1.0, 1.0);
  tnsr::i<DataVector, 3, Frame::Inertial> normal{num_points, 0.0};
  if (which < 6) {
    normal.get(which / 2) = which % 2 == 0 ? 1.0 : -1.0;
    return normal;
  }
  for (size_t pt = 0; pt < num_points; ++pt) {
    std::array<double, 3> n{};
    double norm = 0.0;
    while (norm < 0.1) {
      n = {{symmetric(*generator), symmetric(*generator),
            symmetric(*generator)}};
      norm = std::sqrt(square(n[0]) + square(n[1]) + square(n[2]));
    }
    for (size_t i = 0; i < 3; ++i) {
      normal.get(i)[pt] = gsl::at(n, i) / norm;
    }
  }
  return normal;
}

// ---------------------------------------------------------------------------
// Geometry of curved faces.
// ---------------------------------------------------------------------------
Matrix inverse_of(const Matrix& m) {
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

double determinant_of(const Matrix& m) {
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

std::array<double, 3> random_direction(
    const gsl::not_null<std::mt19937*> generator) {
  std::uniform_real_distribution<double> symmetric(-1.0, 1.0);
  return {
      {symmetric(*generator), symmetric(*generator), symmetric(*generator)}};
}

// The unit normal covector along `direction` in the geometry's metric, at
// one point.
tnsr::i<DataVector, 3, Frame::Inertial> unit_normal(
    const Geometry& geometry, const std::array<double, 3>& direction) {
  const Matrix inverse = inverse_of(geometry.metric);
  double norm_squared = 0.0;
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      norm_squared += gsl::at(gsl::at(inverse, i), j) * gsl::at(direction, i) *
                      gsl::at(direction, j);
    }
  }
  tnsr::i<DataVector, 3, Frame::Inertial> normal{1_st, 0.0};
  for (size_t i = 0; i < 3; ++i) {
    normal.get(i) = gsl::at(direction, i) / std::sqrt(norm_squared);
  }
  return normal;
}

// n^i of a unit normal covector at one point.
std::array<double, 3> raised(const Geometry& geometry,
                             const tnsr::i<DataVector, 3, Frame::Inertial>& n) {
  const Matrix inverse = inverse_of(geometry.metric);
  std::array<double, 3> result{};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      gsl::at(result, i) += gsl::at(gsl::at(inverse, i), j) * n.get(j)[0];
    }
  }
  return result;
}

// The Kerr-Schild slice of the Schwarzschild solution with M = 1 at x.
Geometry kerr_schild(const std::array<double, 3>& x) {
  const double radius = std::sqrt(square(x[0]) + square(x[1]) + square(x[2]));
  const double h = 2.0 / radius;
  Geometry geometry{};
  geometry.lapse = 1.0 / std::sqrt(1.0 + h);
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(geometry.shift, i) = h / (1.0 + h) * gsl::at(x, i) / radius;
    for (size_t j = 0; j < 3; ++j) {
      gsl::at(gsl::at(geometry.metric, i), j) =
          (i == j ? 1.0 : 0.0) +
          h * gsl::at(x, i) * gsl::at(x, j) / square(radius);
    }
  }
  return geometry;
}

// The states of `side` at a point in an orthonormal frame (n, first, second)
// of flat space, as the kernel takes them.
srmhd::PrimitiveState state_in_frame(const FaceSide& side, const size_t pt,
                                     const std::array<double, 3>& n,
                                     const std::array<double, 3>& first,
                                     const std::array<double, 3>& second) {
  const auto components =
      [&pt, &n, &first,
       &second](const tnsr::I<DataVector, 3, Frame::Inertial>& vector) {
        std::array<double, 3> result{};
        for (size_t i = 0; i < 3; ++i) {
          result[0] += vector.get(i)[pt] * gsl::at(n, i);
          result[1] += vector.get(i)[pt] * gsl::at(first, i);
          result[2] += vector.get(i)[pt] * gsl::at(second, i);
        }
        return result;
      };
  const double rho = get(side.rest_mass_density)[pt];
  const double epsilon = get(side.specific_internal_energy)[pt];
  const double pressure = get(side.pressure)[pt];
  const auto b = components(side.magnetic_field);
  return srmhd::PrimitiveState{
      rho,
      epsilon,
      pressure,
      adiabatic_index * pressure / (rho * (1.0 + epsilon) + pressure),
      components(side.spatial_velocity),
      {{b[1], b[2]}}};
}

// A unit vector orthogonal to the unit vector n, and the cross product of n
// with it.
std::pair<std::array<double, 3>, std::array<double, 3>> transverse_pair(
    const std::array<double, 3>& n) {
  std::array<double, 3> first = std::abs(n[2]) < 0.8
                                    ? std::array<double, 3>{{0.0, 0.0, 1.0}}
                                    : std::array<double, 3>{{1.0, 0.0, 0.0}};
  const double projection = first[0] * n[0] + first[1] * n[1] + first[2] * n[2];
  double norm = 0.0;
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(first, i) -= projection * gsl::at(n, i);
    norm += square(gsl::at(first, i));
  }
  for (auto& component : first) {
    component /= std::sqrt(norm);
  }
  return {
      first,
      {{n[1] * first[2] - n[2] * first[1], n[2] * first[0] - n[0] * first[2],
        n[0] * first[1] - n[1] * first[0]}}};
}

// A copy of `state` with every value times 1 + 4 eps u, u uniform in
// [-1, 1]: on a face where round-off decides the root, the copies take each.
srmhd::PrimitiveState nudged(const srmhd::PrimitiveState& state,
                             const gsl::not_null<std::mt19937*> generator) {
  std::uniform_real_distribution<double> symmetric(-1.0, 1.0);
  const auto nudge = [&generator, &symmetric](const double value) {
    return value * (1.0 + 4.0 * std::numeric_limits<double>::epsilon() *
                              symmetric(*generator));
  };
  srmhd::PrimitiveState result = state;
  result.rest_mass_density = nudge(state.rest_mass_density);
  result.specific_internal_energy = nudge(state.specific_internal_energy);
  result.pressure = nudge(state.pressure);
  result.sound_speed_squared = nudge(state.sound_speed_squared);
  for (double& component : result.velocity) {
    component = nudge(component);
  }
  for (double& component : result.transverse_magnetic_field) {
    component = nudge(component);
  }
  return result;
}

// The flux of the kernel at a point of a flat face, as the ten corrections, in
// a frame of the test's own: the unit normal n from the interior to the
// exterior and a transverse pair built from another helper vector than the
// class uses (transverse_pair), turned by `angle` about n, with every value of
// the two states nudged by 4 ulp if `nudge`. The normal field is the state of
// the divergence cleaning pair's fan, whose speeds are -1 and 1 in flat
// space, and its flux the pair's. The corrections of D Y_e and Phi, which the
// kernel does not give, are those of `corrections`.
Values kernel_corrections(const gsl::not_null<hllx::Result*> result,
                          const gsl::not_null<std::mt19937*> generator,
                          const FaceSide& interior, const FaceSide& exterior,
                          const std::array<double, 3>& n, const size_t pt,
                          const Values& corrections, const double angle,
                          const bool nudge) {
  const auto [first, second] = transverse_pair(n);
  const auto normal_component =
      [&pt, &n](const tnsr::I<DataVector, 3, Frame::Inertial>& vector) {
        return vector.get(0)[pt] * n[0] + vector.get(1)[pt] * n[1] +
               vector.get(2)[pt] * n[2];
      };
  const double b_n_interior = normal_component(interior.magnetic_field);
  const double b_n_exterior = normal_component(exterior.magnetic_field);
  const double phi_interior = get(interior.divergence_cleaning_field)[pt];
  const double phi_exterior = get(exterior.divergence_cleaning_field)[pt];
  const double normal_field =
      0.5 * (b_n_interior + b_n_exterior + phi_interior - phi_exterior);
  const double normal_field_flux =
      0.5 * (phi_interior + phi_exterior - (b_n_exterior - b_n_interior));
  const double cosine = std::cos(angle);
  const double sine = std::sin(angle);
  std::array<double, 3> turned_first{};
  std::array<double, 3> turned_second{};
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(turned_first, i) =
        cosine * gsl::at(first, i) + sine * gsl::at(second, i);
    gsl::at(turned_second, i) =
        cosine * gsl::at(second, i) - sine * gsl::at(first, i);
  }
  srmhd::PrimitiveState left =
      state_in_frame(interior, pt, n, turned_first, turned_second);
  srmhd::PrimitiveState right =
      state_in_frame(exterior, pt, n, turned_first, turned_second);
  if (nudge) {
    left = nudged(left, generator);
    right = nudged(right, generator);
  }
  srmhd::StateVector flux{};
  {
    const ScopedFpeState disable_fpes(false);
    *result = hllx::hllx_flux(make_not_null(&flux), left, right, normal_field,
                              adiabatic_index, 0.0);
  }
  Values kernel_values{};
  kernel_values[0] = flux[srmhd::density_index];
  kernel_values[2] = flux[srmhd::energy_index];
  kernel_values[1] = corrections[1];
  kernel_values[9] = corrections[9];
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(kernel_values, 3 + i) =
        flux[srmhd::normal_momentum_index] * gsl::at(n, i) +
        flux[srmhd::first_transverse_momentum_index] *
            gsl::at(turned_first, i) +
        flux[srmhd::second_transverse_momentum_index] *
            gsl::at(turned_second, i);
    gsl::at(kernel_values, 6 + i) =
        normal_field_flux * gsl::at(n, i) +
        flux[srmhd::first_transverse_field_index] * gsl::at(turned_first, i) +
        flux[srmhd::second_transverse_field_index] * gsl::at(turned_second, i);
  }
  return kernel_values;
}

// Whether `corrections` at a point of a flat face are the kernel's flux on a
// copy of the face in another frame of the test's own, every value nudged by 4
// ulp (kernel_corrections), within 400 copies. Where round-off decides the
// outcome of the kernel's iterations, the copies take each.
bool is_kernel_flux_on_a_copy(const gsl::not_null<std::mt19937*> generator,
                              const FaceSide& interior,
                              const FaceSide& exterior,
                              const std::array<double, 3>& n, const size_t pt,
                              const Values& corrections) {
  std::uniform_real_distribution<double> angle(0.0, 2.0 * std::numbers::pi);
  hllx::Result result{};
  for (size_t copy = 0; copy < 400; ++copy) {
    if (difference(corrections,
                   kernel_corrections(make_not_null(&result), generator,
                                      interior, exterior, n, pt, corrections,
                                      angle(*generator), true)) <= 1.0e-8) {
      return true;
    }
  }
  return false;
}

// On a flat face: the fluxes of D, tau, S and B change sign under the
// exchange of the two sides to the last bit; the strong form is the weak form
// minus the interior's normal flux; and the fluxes are those of the kernel
// for the two states in an orthonormal frame of the test's own, with the
// state of the divergence cleaning pair's fan as the normal field.
void test_flat_faces(const gsl::not_null<std::mt19937*> generator) {
  const size_t num_points = 5;
  const Hllx correction{1.0e-30, 1.0e-8};
  size_t points = 0;
  size_t seven_wave_points = 0;
  size_t newton_steps = 0;
  size_t other_roots = 0;
  for (size_t which = 0; which < 24; ++which) {
    const auto normal = some_normal(generator, num_points, which);
    const FaceSide interior = random_side(generator, num_points);
    const FaceSide exterior = random_side(generator, num_points);
    PackageData packaged_interior{num_points};
    PackageData packaged_exterior{num_points};
    package(make_not_null(&packaged_interior), correction, interior, normal);
    package(make_not_null(&packaged_exterior), correction, exterior,
            negated(normal));
    const Corrections weak =
        boundary_terms(correction, packaged_interior, packaged_exterior,
                       dg::Formulation::WeakInertial);
    // The same face seen from the exterior
    const std::array<const PackageData*, 2> sides{
        {&packaged_exterior, &packaged_interior}};
    const Corrections swapped = boundary_terms(correction, *sides[0], *sides[1],
                                               dg::Formulation::WeakInertial);
    const Corrections strong =
        boundary_terms(correction, packaged_interior, packaged_exterior,
                       dg::Formulation::StrongInertial);
    for (size_t pt = 0; pt < num_points; ++pt) {
      CAPTURE(which);
      CAPTURE(pt);
      const Values weak_values = values(weak, pt);
      const Values swapped_values = values(swapped, pt);
      for (const size_t k : {0_st, 2_st, 3_st, 4_st, 5_st, 6_st, 7_st, 8_st}) {
        CAPTURE(k);
        CHECK(gsl::at(weak_values, k) == -gsl::at(swapped_values, k));
      }
      check_close(
          values(strong, pt),
          [&weak_values, &packaged_interior, &pt]() {
            Values result = weak_values;
            const Values fluxes = normal_fluxes(packaged_interior, pt);
            for (size_t k = 0; k < result.size(); ++k) {
              gsl::at(result, k) -= gsl::at(fluxes, k);
            }
            return result;
          }(),
          1.0e-14, "strong");

      // The kernel in a frame of the test's own. The two frames give the same
      // flux to round-off, amplified by the iterations. Where round-off
      // decides the root, the two frames may end on different ones; the
      // class's flux is then the kernel's on a copy of the face in another
      // frame, every value nudged by 4 ulp.
      const std::array<double, 3> n{
          {get<0>(normal)[pt], get<1>(normal)[pt], get<2>(normal)[pt]}};
      hllx::Result kernel_result{};
      const Values expected =
          kernel_corrections(make_not_null(&kernel_result), generator, interior,
                             exterior, n, pt, weak_values, 0.0, false);
      ++points;
      if (kernel_result.outcome == hllx::Outcome::SevenWave) {
        ++seven_wave_points;
      }
      newton_steps += kernel_result.newton_steps;
      const double largest = difference(weak_values, expected);
      if (largest > 1.0e-8) {
        ++other_roots;
        CAPTURE(largest);
        CHECK(is_kernel_flux_on_a_copy(generator, interior, exterior, n, pt,
                                       weak_values));
      }
    }
  }
  CAPTURE(other_roots);
  CHECK(other_roots <= 5);
  // the seven-wave fan is reached at many of the points (about 30 % of them;
  // an eighth leaves room for the scatter of 120 points)
  CAPTURE(seven_wave_points);
  CHECK(seven_wave_points > points / 8);
  CHECK(newton_steps > 0);
}

// The same state on both sides: the strong-form correction vanishes to
// round-off, in the field-aligned branch too (Test_HllxKernel.cpp,
// check_uniform_flux). The largest on seeds 1-3560 was 8.7e-13 of the scale;
// the tolerance is about a hundred times that. Random states rarely take the
// branch: seed 4503 has the only such point found on seeds 1-10 000.
void test_uniform_state(const gsl::not_null<std::mt19937*> generator) {
  const size_t num_points = 5;
  const Hllx correction{1.0e-30, 1.0e-8};
  const double tolerance = 1.0e-10;
  for (size_t which = 0; which < 10; ++which) {
    const auto normal = some_normal(generator, num_points, which);
    const FaceSide side = random_side(generator, num_points);
    PackageData packaged{num_points};
    package(make_not_null(&packaged), correction, side, normal);
    const Corrections strong =
        solve(correction, side, side, normal, dg::Formulation::StrongInertial);
    for (size_t pt = 0; pt < num_points; ++pt) {
      CAPTURE(which);
      CAPTURE(pt);
      const double scale =
          std::max(1.0, largest_magnitude(normal_fluxes(packaged, pt)));
      CHECK(largest_magnitude(values(strong, pt)) <= tolerance * scale);
    }
  }
}

// A lapse alone (gamma = delta, beta = 0) rescales time,
// so the correction at the lapse alpha is alpha times the one in flat space.
void test_lapse_rescaling(const gsl::not_null<std::mt19937*> generator) {
  const size_t num_points = 5;
  const Hllx correction{1.0e-30, 1.0e-8};
  size_t other_outcomes = 0;
  for (size_t which = 0; which < 8; ++which) {
    CAPTURE(which);
    const auto normal = some_normal(generator, num_points, which);
    FaceSide interior = random_side(generator, num_points);
    FaceSide exterior = random_side(generator, num_points);
    const Corrections flat = solve(correction, interior, exterior, normal,
                                   dg::Formulation::WeakInertial);
    const double lapse = 0.45;
    interior.geometry.lapse = lapse;
    exterior.geometry.lapse = lapse;
    complete(make_not_null(&interior));
    complete(make_not_null(&exterior));
    const Corrections lapsed = solve(correction, interior, exterior, normal,
                                     dg::Formulation::WeakInertial);
    for (size_t pt = 0; pt < num_points; ++pt) {
      CAPTURE(pt);
      Values scaled = values(lapsed, pt);
      for (double& x : scaled) {
        x /= lapse;
      }
      // The kernel gets the same states at either lapse, but the normal field
      // of the cleaning pair's fan can differ in its last bit or two. Where
      // the seven-wave stage continues in the slow speeds, a step that
      // converges at one normal field can fail at the other: the two
      // corrections are then fans at different slow speeds, or one is the
      // HLLD fan where the last fan's states are not physical. These are two
      // outcomes, not two roots of the same equations (the six points where
      // the two differ by more than 1e-3 on seeds 1-10 000, traced). Their
      // difference has no bound; the lapsed correction is the kernel's flux
      // on a copy of the face, as in test_flat_faces. Two outcomes are rare:
      // 3 of the 142 400 points of seeds 1-3560, never two in a seed.
      const double largest = difference(scaled, values(flat, pt));
      if (largest > 1.0e-10) {
        ++other_outcomes;
        CAPTURE(largest);
        const std::array<double, 3> n{
            {get<0>(normal)[pt], get<1>(normal)[pt], get<2>(normal)[pt]}};
        CHECK(is_kernel_flux_on_a_copy(generator, interior, exterior, n, pt,
                                       scaled));
      }
    }
  }
  CAPTURE(other_outcomes);
  CHECK(other_outcomes <= 2);
}

// A random rotation of flat space, from a random unit quaternion.
Matrix random_rotation(const gsl::not_null<std::mt19937*> generator) {
  std::normal_distribution<double> gaussian(0.0, 1.0);
  std::array<double, 4> q{};
  double norm = 0.0;
  while (norm < 0.1) {
    q = {{gaussian(*generator), gaussian(*generator), gaussian(*generator),
          gaussian(*generator)}};
    norm = std::sqrt(square(q[0]) + square(q[1]) + square(q[2]) + square(q[3]));
  }
  const double w = q[0] / norm;
  const double x = q[1] / norm;
  const double y = q[2] / norm;
  const double z = q[3] / norm;
  return {{{{1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),
             2.0 * (x * z + y * w)}},
           {{2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z),
             2.0 * (y * z - x * w)}},
           {{2.0 * (x * z - y * w), 2.0 * (y * z + x * w),
             1.0 - 2.0 * (x * x + y * y)}}}};
}

// A side of a face in flat space turned by `rotation`.
FaceSide rotated(const FaceSide& side, const Matrix& rotation) {
  FaceSide result = side;
  for (size_t i = 0; i < 3; ++i) {
    result.spatial_velocity.get(i) = 0.0;
    result.magnetic_field.get(i) = 0.0;
    for (size_t k = 0; k < 3; ++k) {
      result.spatial_velocity.get(i) +=
          gsl::at(gsl::at(rotation, i), k) * side.spatial_velocity.get(k);
      result.magnetic_field.get(i) +=
          gsl::at(gsl::at(rotation, i), k) * side.magnetic_field.get(k);
    }
  }
  complete(make_not_null(&result));
  return result;
}

// The corrections of a face in flat space turned by `rotation`, turned back.
Values turned_back(const Values& turned, const Matrix& rotation) {
  Values result = turned;
  for (size_t k = 0; k < 3; ++k) {
    gsl::at(result, 3 + k) = 0.0;
    gsl::at(result, 6 + k) = 0.0;
    for (size_t j = 0; j < 3; ++j) {
      gsl::at(result, 3 + k) +=
          gsl::at(gsl::at(rotation, j), k) * gsl::at(turned, 3 + j);
      gsl::at(result, 6 + k) +=
          gsl::at(gsl::at(rotation, j), k) * gsl::at(turned, 6 + j);
    }
  }
  return result;
}

// Minkowski space in linear coordinates
// x^k = A^k_i (x'^i + beta'^i t), with t_inertial = alpha t and a tangential
// shift (beta'^i n'_i = 0). The numerical flux maps back to the flux of the
// inertial states in flat space, G'(D) = alpha |det A| G(D),
// G'(S_j) = alpha |det A| A^k_j G(S_k), G'(B^j) = alpha |det A| (A^-1)^j_k
// G(B^k). The two are solved in different transverse frames. Where the
// seven-wave fan is on the edge of converging, whether the last stage of its
// continuation converges can depend on that frame; the flux in the primed
// coordinates is then the flux of the flat face turned by a rotation, which
// the class poses in another frame.
void test_minkowski_in_linear_coordinates(
    const gsl::not_null<std::mt19937*> generator) {
  std::uniform_real_distribution<double> symmetric(-1.0, 1.0);
  const Hllx correction{1.0e-30, 1.0e-8};
  size_t trials = 0;
  size_t other_frames = 0;
  for (size_t trial = 0; trial < 24; ++trial) {
    CAPTURE(trial);
    Matrix a{};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        gsl::at(gsl::at(a, i), j) =
            (i == j ? 1.0 : 0.0) + 0.4 * symmetric(*generator);
      }
    }
    if (std::abs(determinant_of(a)) < 0.1) {
      continue;
    }
    ++trials;
    const Matrix a_inverse = inverse_of(a);
    const double abs_det = std::abs(determinant_of(a));
    const Geometry inertial{};
    const auto normal = unit_normal(inertial, random_direction(generator));
    const FaceSide interior = random_side(generator, 1);
    const FaceSide exterior = random_side(generator, 1);

    Geometry primed{};
    primed.lapse = 0.8;
    tnsr::i<DataVector, 3, Frame::Inertial> normal_primed{1_st, 0.0};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        gsl::at(gsl::at(primed.metric, i), j) = 0.0;
        for (size_t k = 0; k < 3; ++k) {
          gsl::at(gsl::at(primed.metric, i), j) +=
              gsl::at(gsl::at(a, k), i) * gsl::at(gsl::at(a, k), j);
        }
      }
      for (size_t k = 0; k < 3; ++k) {
        normal_primed.get(i) += gsl::at(gsl::at(a, k), i) * normal.get(k);
      }
    }
    const auto raw = random_direction(generator);
    const std::array<double, 3> n_up = raised(primed, normal_primed);
    double raw_n = 0.0;
    for (size_t i = 0; i < 3; ++i) {
      raw_n += gsl::at(raw, i) * normal_primed.get(i)[0];
    }
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(primed.shift, i) =
          0.3 * (gsl::at(raw, i) - raw_n * gsl::at(n_up, i));
    }
    const auto map = [&a_inverse, &primed](const FaceSide& side) {
      FaceSide result = side;
      result.geometry = primed;
      for (size_t i = 0; i < 3; ++i) {
        result.spatial_velocity.get(i) = 0.0;
        result.magnetic_field.get(i) = 0.0;
        for (size_t k = 0; k < 3; ++k) {
          result.spatial_velocity.get(i) +=
              gsl::at(gsl::at(a_inverse, i), k) * side.spatial_velocity.get(k);
          result.magnetic_field.get(i) +=
              gsl::at(gsl::at(a_inverse, i), k) * side.magnetic_field.get(k);
        }
      }
      complete(make_not_null(&result));
      return result;
    };
    const Values flat = values(solve(correction, interior, exterior, normal,
                                     dg::Formulation::WeakInertial),
                               0);
    const Values in_primed =
        values(solve(correction, map(interior), map(exterior), normal_primed,
                     dg::Formulation::WeakInertial),
               0);
    const double scale = primed.lapse * abs_det;
    const auto to_primed = [&a, &a_inverse, &scale](const Values& in_flat) {
      Values result{};
      result[0] = scale * in_flat[0];
      result[1] = scale * in_flat[1];
      result[2] = scale * in_flat[2];
      result[9] = scale * in_flat[9];
      for (size_t j = 0; j < 3; ++j) {
        for (size_t k = 0; k < 3; ++k) {
          gsl::at(result, 3 + j) +=
              scale * gsl::at(gsl::at(a, k), j) * gsl::at(in_flat, 3 + k);
          gsl::at(result, 6 + j) += scale * gsl::at(gsl::at(a_inverse, j), k) *
                                    gsl::at(in_flat, 6 + k);
        }
      }
      return result;
    };
    const double largest = difference(in_primed, to_primed(flat));
    if (largest > 1.0e-9) {
      ++other_frames;
      bool found = false;
      for (size_t copy = 0; copy < 400 and not found; ++copy) {
        const Matrix rotation = random_rotation(generator);
        tnsr::i<DataVector, 3, Frame::Inertial> turned_normal{1_st, 0.0};
        for (size_t i = 0; i < 3; ++i) {
          for (size_t k = 0; k < 3; ++k) {
            turned_normal.get(i) +=
                gsl::at(gsl::at(rotation, i), k) * normal.get(k);
          }
        }
        const Values turned =
            values(solve(correction, rotated(interior, rotation),
                         rotated(exterior, rotation), turned_normal,
                         dg::Formulation::WeakInertial),
                   0);
        found = difference(in_primed,
                           to_primed(turned_back(turned, rotation))) <= 1.0e-9;
      }
      CAPTURE(largest);
      CHECK(found);
    }
  }
  // the frame rarely decides the root
  CHECK(trials > 0);
  CAPTURE(other_frames);
  CHECK(other_frames <= 3);
}

// Conservation on faces of the Kerr-Schild slice of Schwarzschild (M = 1),
// outside the horizon and inside it: the corrections of the two elements
// sharing a face are opposite, to the last bit for D, tau, S and B where the
// face is solved.
void test_kerr_schild_conservation(
    const gsl::not_null<std::mt19937*> generator) {
  const Hllx correction{1.0e-30, 1.0e-8};
  for (const double radius : {6.0, 1.5}) {
    for (size_t trial = 0; trial < 8; ++trial) {
      CAPTURE(radius);
      CAPTURE(trial);
      auto x = random_direction(generator);
      const double norm = std::sqrt(square(x[0]) + square(x[1]) + square(x[2]));
      for (double& component : x) {
        component *= radius / norm;
      }
      const Geometry geometry = kerr_schild(x);
      const bool radial = trial % 2 == 0;
      const auto normal =
          unit_normal(geometry, radial ? x : random_direction(generator));
      const FaceSide left = random_side(generator, 1, geometry);
      const FaceSide right = random_side(generator, 1, geometry);
      const Values from_left = values(
          solve(correction, left, right, normal, dg::Formulation::WeakInertial),
          0);
      const Values from_right =
          values(solve(correction, right, left, negated(normal),
                       dg::Formulation::WeakInertial),
                 0);
      for (const size_t k : {0_st, 2_st, 3_st, 4_st, 5_st, 6_st, 7_st, 8_st}) {
        CAPTURE(k);
        CHECK(gsl::at(from_left, k) == -gsl::at(from_right, k));
      }
      Values minus_from_right = from_right;
      for (double& component : minus_from_right) {
        component = -component;
      }
      check_close(from_left, minus_from_right, 1.0e-13, "conservation");
    }
  }
}

// Discrete conservation by construction on random curved faces.
void test_canonical_orientation(const gsl::not_null<std::mt19937*> generator) {
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  const Hllx correction{1.0e-30, 1.0e-8};
  for (size_t trial = 0; trial < 40; ++trial) {
    CAPTURE(trial);
    Geometry geometry{};
    geometry.metric = random_metric(generator, 0.3);
    geometry.lapse = 0.4 + unit(*generator);
    for (double& component : geometry.shift) {
      component = 0.4 * (2.0 * unit(*generator) - 1.0);
    }
    const auto normal = unit_normal(geometry, random_direction(generator));
    const FaceSide left = random_side(generator, 1, geometry);
    const FaceSide right = random_side(generator, 1, geometry);
    const Values from_left = values(
        solve(correction, left, right, normal, dg::Formulation::WeakInertial),
        0);
    const Values from_right =
        values(solve(correction, right, left, negated(normal),
                     dg::Formulation::WeakInertial),
               0);
    for (const size_t k : {0_st, 2_st, 3_st, 4_st, 5_st, 6_st, 7_st, 8_st}) {
      CAPTURE(k);
      CHECK(gsl::at(from_left, k) == -gsl::at(from_right, k));
    }
  }
}

// Faces with the field and the velocity along the normal take the
// field-aligned branch through the class; with a transverse velocity above
// its tolerance they do not.
void test_field_aligned_faces(const gsl::not_null<std::mt19937*> generator) {
  const size_t num_points = 5;
  const Hllx correction{1.0e-30, 1.0e-8};
  std::uniform_real_distribution<double> symmetric(-1.0, 1.0);
  for (const bool across : {false, true}) {
    CAPTURE(across);
    std::array<size_t, 8> outcomes{};
    size_t points = 0;
    for (size_t which = 6; which < 16; ++which) {
      const auto normal = some_normal(generator, num_points, which);
      const auto aligned = [&](const FaceSide& random) {
        FaceSide side = random;
        for (size_t pt = 0; pt < num_points; ++pt) {
          const double v_n = 0.3 * symmetric(*generator);
          // v_A^2 >= 0.9: B^2 >= 9 rho h
          const double rho_h =
              get(side.rest_mass_density)[pt] *
                  (1.0 + get(side.specific_internal_energy)[pt]) +
              get(side.pressure)[pt];
          const double b_n = 4.0 * std::sqrt(rho_h);
          // a transverse velocity with B_n^2 v_t^2 / 2 = 0.05 p
          const double v_t =
              across ? std::sqrt(0.1 * get(side.pressure)[pt]) / b_n : 0.0;
          const std::array<double, 3> n{
              {get<0>(normal)[pt], get<1>(normal)[pt], get<2>(normal)[pt]}};
          const std::array<double, 3> t =
              std::abs(n[2]) < 0.8 ? std::array<double, 3>{{-n[1], n[0], 0.0}}
                                   : std::array<double, 3>{{0.0, -n[2], n[1]}};
          const double t_norm =
              std::sqrt(square(t[0]) + square(t[1]) + square(t[2]));
          for (size_t i = 0; i < 3; ++i) {
            side.spatial_velocity.get(i)[pt] =
                v_n * gsl::at(n, i) + v_t * gsl::at(t, i) / t_norm;
            side.magnetic_field.get(i)[pt] = b_n * gsl::at(n, i);
          }
          get(side.divergence_cleaning_field)[pt] = 0.0;
        }
        complete(make_not_null(&side));
        return side;
      };
      // both sides with the same normal field
      FaceSide interior = aligned(random_side(generator, num_points));
      FaceSide exterior = aligned(random_side(generator, num_points));
      for (size_t i = 0; i < 3; ++i) {
        exterior.magnetic_field.get(i) = interior.magnetic_field.get(i);
      }
      complete(make_not_null(&exterior));
      const Corrections result = solve(correction, interior, exterior, normal,
                                       dg::Formulation::WeakInertial);
      // The kernel in a frame of the test's own decides the branch. On the
      // field-aligned faces, whose flux is a closed form, the class's flux is
      // the kernel's; with the transverse velocity the iteration can end
      // differently in the two frames, so only the branch is checked.
      for (size_t pt = 0; pt < num_points; ++pt) {
        CAPTURE(pt);
        const std::array<double, 3> n{
            {get<0>(normal)[pt], get<1>(normal)[pt], get<2>(normal)[pt]}};
        const auto [first, second] = transverse_pair(n);
        double b_n = 0.0;
        for (size_t i = 0; i < 3; ++i) {
          b_n += interior.magnetic_field.get(i)[pt] * gsl::at(n, i);
        }
        srmhd::StateVector flux{};
        hllx::Result kernel_result{};
        {
          const ScopedFpeState disable_fpes(false);
          kernel_result =
              hllx::hllx_flux(make_not_null(&flux),
                              state_in_frame(interior, pt, n, first, second),
                              state_in_frame(exterior, pt, n, first, second),
                              b_n, adiabatic_index, 0.0);
        }
        const Values class_values = values(result, pt);
        CHECK(std::all_of(class_values.begin(), class_values.end(),
                          [](const double x) { return std::isfinite(x); }));
        if (not across) {
          CHECK(class_values[0] == Approx::custom().epsilon(1.0e-8).scale(1.0)(
                                       flux[srmhd::density_index]));
        }
        ++gsl::at(outcomes, static_cast<size_t>(kernel_result.outcome));
      }
      points += num_points;
    }
    const auto count = [&outcomes](const hllx::Outcome outcome) {
      return gsl::at(outcomes, static_cast<size_t>(outcome));
    };
    CAPTURE(count(hllx::Outcome::FieldAligned));
    CAPTURE(count(hllx::Outcome::Supersonic));
    if (across) {
      CHECK(count(hllx::Outcome::FieldAligned) == 0);
      CHECK(count(hllx::Outcome::FieldAlignedFallback) == 0);
    } else {
      CHECK(count(hllx::Outcome::FieldAligned) +
                count(hllx::Outcome::Supersonic) ==
            points);
      CHECK(count(hllx::Outcome::FieldAligned) > 0);
    }
  }
}

// Faces in the field-aligned branch with a transverse field and velocity on
// both sides, different on the two, where the branch's Delta* does not
// vanish: the fluxes of D, tau, S and B change sign under the exchange of the
// two sides to the last bit. The random faces of test_flat_faces and
// test_canonical_orientation practically never reach the branch.
void test_field_aligned_exchange(const gsl::not_null<std::mt19937*> generator) {
  const size_t num_points = 5;
  const Hllx correction{1.0e-30, 1.0e-8};
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  size_t points = 0;
  size_t branch_points = 0;
  for (size_t which = 0; which < 16; ++which) {
    CAPTURE(which);
    const auto normal = some_normal(generator, num_points, which);
    FaceSide left = random_side(generator, num_points);
    FaceSide right = random_side(generator, num_points);
    for (size_t pt = 0; pt < num_points; ++pt) {
      const std::array<double, 3> n{
          {get<0>(normal)[pt], get<1>(normal)[pt], get<2>(normal)[pt]}};
      const auto [first, second] = transverse_pair(n);
      // v_A^2 >= 0.9 on both sides: (B^n)^2 >= 9 rho h
      double b_n = 0.0;
      for (const FaceSide* side : {&left, &right}) {
        b_n = std::max(
            b_n, 4.0 * std::sqrt(
                           get(side->rest_mass_density)[pt] *
                               (1.0 + get(side->specific_internal_energy)[pt]) +
                           get(side->pressure)[pt]));
      }
      b_n *= unit(*generator) < 0.5 ? -1.0 : 1.0;
      // the transverse parts up to 0.9 of the gates' limits
      for (FaceSide* side : {&left, &right}) {
        const double pressure_limit =
            std::sqrt(2.0 * hllx::field_aligned_pressure_tolerance *
                      get(side->pressure)[pt]);
        const double b_t =
            0.9 * unit(*generator) *
            std::min(hllx::field_aligned_tolerance * std::abs(b_n),
                     pressure_limit);
        const double v_t =
            0.9 * unit(*generator) * pressure_limit / std::abs(b_n);
        const double v_n = 0.3 * (2.0 * unit(*generator) - 1.0);
        const double b_angle = 2.0 * std::numbers::pi * unit(*generator);
        const double v_angle = 2.0 * std::numbers::pi * unit(*generator);
        for (size_t i = 0; i < 3; ++i) {
          side->spatial_velocity.get(i)[pt] =
              v_n * gsl::at(n, i) +
              v_t * (std::cos(v_angle) * gsl::at(first, i) +
                     std::sin(v_angle) * gsl::at(second, i));
          side->magnetic_field.get(i)[pt] =
              b_n * gsl::at(n, i) +
              b_t * (std::cos(b_angle) * gsl::at(first, i) +
                     std::sin(b_angle) * gsl::at(second, i));
        }
        get(side->divergence_cleaning_field)[pt] = 0.0;
      }
    }
    complete(make_not_null(&left));
    complete(make_not_null(&right));
    const Corrections from_left =
        solve(correction, left, right, normal, dg::Formulation::WeakInertial);
    const Corrections from_right =
        solve(correction, right, left, negated(normal),
              dg::Formulation::WeakInertial);
    for (size_t pt = 0; pt < num_points; ++pt) {
      CAPTURE(pt);
      const Values a = values(from_left, pt);
      const Values b = values(from_right, pt);
      CHECK(largest_magnitude(a) > 0.0);
      for (const size_t k : {0_st, 2_st, 3_st, 4_st, 5_st, 6_st, 7_st, 8_st}) {
        CAPTURE(k);
        CHECK(gsl::at(a, k) == -gsl::at(b, k));
      }
      // the kernel in a frame of the test's own takes the branch
      const std::array<double, 3> n{
          {get<0>(normal)[pt], get<1>(normal)[pt], get<2>(normal)[pt]}};
      const auto [first, second] = transverse_pair(n);
      double b_n = 0.0;
      for (size_t i = 0; i < 3; ++i) {
        b_n += left.magnetic_field.get(i)[pt] * gsl::at(n, i);
      }
      srmhd::StateVector flux{};
      hllx::Result result{};
      {
        const ScopedFpeState disable_fpes(false);
        result = hllx::hllx_flux(make_not_null(&flux),
                                 state_in_frame(left, pt, n, first, second),
                                 state_in_frame(right, pt, n, first, second),
                                 b_n, adiabatic_index, 0.0);
      }
      ++points;
      if (result.outcome == hllx::Outcome::FieldAligned) {
        ++branch_points;
      }
    }
  }
  CAPTURE(branch_points);
  CHECK(branch_points == points);
}
}  // namespace

SPECTRE_TEST_CASE("Unit.GrMhd.ValenciaDivClean.BoundaryCorrections.Hllx",
                  "[Unit][GrMhd]") {
  PUPable_reg(grmhd::ValenciaDivClean::BoundaryCorrections::Hllx);
  MAKE_GENERATOR(gen);
  test_flat_faces(make_not_null(&gen));
  test_uniform_state(make_not_null(&gen));
  test_lapse_rescaling(make_not_null(&gen));
  test_minkowski_in_linear_coordinates(make_not_null(&gen));
  test_kerr_schild_conservation(make_not_null(&gen));
  test_canonical_orientation(make_not_null(&gen));
  test_field_aligned_faces(make_not_null(&gen));

  using system = grmhd::ValenciaDivClean::System;
  const tuples::TaggedTuple<hydro::Tags::GrmhdEquationOfState> volume_data{
      EquationsOfState::IdealFluid<true>{adiabatic_index}.promote_to_3d_eos()};
  const Mesh<2> face_mesh{5, Spectral::Basis::Legendre,
                          Spectral::Quadrature::Gauss};
  // As in Test_Hlld.cpp: the helper's random values do not belong to each
  // other, so its check of a zero correction for a smooth solution cannot
  // hold.
  const tuples::TaggedTuple<
      helpers::Tags::Range<gr::Tags::Lapse<DataVector>>,
      helpers::Tags::Range<gr::Tags::Shift<DataVector, 3>>,
      helpers::Tags::Range<hydro::Tags::RestMassDensity<DataVector>>,
      helpers::Tags::Range<hydro::Tags::SpatialVelocity<DataVector, 3>>,
      helpers::Tags::Range<hydro::Tags::Temperature<DataVector>>>
      ranges_curved{std::array{0.3, 1.0}, std::array{0.01, 0.02},
                    std::array{0.5, 1.5}, std::array{-0.3, 0.3},
                    std::array{0.2, 0.6}};
  helpers::test_boundary_correction_conservation<system>(
      make_not_null(&gen), Hllx{1.0e-30, 1.0e-8}, face_mesh, volume_data,
      ranges_curved, helpers::ZeroOnSmoothSolution::No);
  const tuples::TaggedTuple<
      helpers::Tags::Range<gr::Tags::Lapse<DataVector>>,
      helpers::Tags::Range<gr::Tags::Shift<DataVector, 3>>,
      helpers::Tags::Range<gr::Tags::SpatialMetric<DataVector, 3>>,
      helpers::Tags::Range<hydro::Tags::RestMassDensity<DataVector>>,
      helpers::Tags::Range<hydro::Tags::SpatialVelocity<DataVector, 3>>,
      helpers::Tags::Range<hydro::Tags::Temperature<DataVector>>>
      ranges_flat{std::array{1.0, 1.0},   std::array{0.0, 0.0},
                  std::array{-1.0, -1.0}, std::array{0.5, 1.5},
                  std::array{-0.3, 0.3},  std::array{0.2, 0.6}};
  helpers::test_boundary_correction_conservation<system>(
      make_not_null(&gen), Hllx{1.0e-30, 1.0e-8}, face_mesh, volume_data,
      ranges_flat, helpers::ZeroOnSmoothSolution::No);

  const auto created =
      TestHelpers::test_factory_creation<evolution::BoundaryCorrection, Hllx>(
          "Hllx:\n"
          "  MagneticFieldMagnitudeForHydro: 1.0e-30\n"
          "  LightSpeedDensityCutoff: 1.0e-8\n");
  helpers::test_boundary_correction_conservation<system>(
      make_not_null(&gen), dynamic_cast<const Hllx&>(*created), face_mesh,
      volume_data, ranges_flat, helpers::ZeroOnSmoothSolution::No);
  test_serialization(Hllx{1.0e-30, 1.0e-8});

  CHECK_FALSE(Hllx{1.0e-30, 1.0e-8} != Hllx{1.0e-30, 1.0e-8});
  CHECK(Hllx{1.0e-30, 1.0e-8} != Hllx{2.0e-30, 1.0e-8});
  CHECK(Hllx{1.0e-30, 1.0e-8} != Hllx{1.0e-30, 2.0e-8});

  test_field_aligned_exchange(make_not_null(&gen));
}
