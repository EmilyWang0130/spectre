// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <utility>

#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/ExtractPoint.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Tensor/EagerMath/DeterminantAndInverse.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Evolution/BoundaryCorrection.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/Hlld.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/HlldKernel.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/SpecialRelativisticMhd.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/ConservativeFromPrimitive.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Fluxes.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/System.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "Framework/Pypp.hpp"
#include "Framework/SetupLocalPythonEnvironment.hpp"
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
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/ErrorHandling/FloatingPointExceptions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Literals.hpp"
#include "Utilities/TMPL.hpp"

namespace {
namespace helpers = TestHelpers::evolution::dg;
namespace srmhd = grmhd::ValenciaDivClean::SpecialRelativisticMhd_detail;
namespace hlld =
    grmhd::ValenciaDivClean::BoundaryCorrections::HlldKernel_detail;
using Hlld = grmhd::ValenciaDivClean::BoundaryCorrections::Hlld;
namespace Tags = grmhd::ValenciaDivClean::Tags;
using Matrix = std::array<std::array<double, 3>, 3>;

constexpr double adiabatic_index = 5.0 / 3.0;

// The Python reference has the equation of state of the test built in.
struct ConvertIdealGas {
  using unpacked_container = bool;
  using packed_container = EquationsOfState::EquationOfState<true, 3>;
  using packed_type = bool;

  static inline unpacked_container unpack(const packed_container& /*packed*/,
                                          const size_t /*grid_point_index*/) {
    return true;
  }

  [[noreturn]] static inline void pack(
      const gsl::not_null<packed_container*> /*packed*/,
      const unpacked_container& /*unpacked*/,
      const size_t /*grid_point_index*/) {
    ERROR("Should not be converting an EOS from an unpacked to a packed type");
  }

  static inline size_t get_size(const packed_container& /*packed*/) {
    return 1;
  }
};

using PackageData = Variables<Hlld::dg_package_field_tags>;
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
    const Hlld& correction, const FaceSide& side,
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
    const Hlld& correction,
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
Corrections solve(const Hlld& correction, const FaceSide& interior,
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

// The Python reference at one point of a face.
template <typename... PackageTags>
auto python_boundary_terms(
    const Variables<tmpl::list<PackageTags...>>& interior,
    const Variables<tmpl::list<PackageTags...>>& exterior, const size_t point,
    const bool use_strong_form) {
  using Result =
      std::tuple<Scalar<double>, Scalar<double>, Scalar<double>,
                 tnsr::i<double, 3, Frame::Inertial>,
                 tnsr::I<double, 3, Frame::Inertial>, Scalar<double>>;
  return pypp::call<Result>("Hlld", "dg_boundary_terms",
                            extract_point(get<PackageTags>(interior), point)...,
                            extract_point(get<PackageTags>(exterior), point)...,
                            use_strong_form);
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

// The weak-form correction at a point of a static face in flat space from the
// solver's function, in a frame of the test's own: the normal from the
// interior to the exterior and a transverse pair built from another helper
// vector than the class uses. In flat space the flux of the normal field
// along the normal is Phi and the speeds of the pair are -1 and 1. The
// corrections of Ye and Phi are not the solver's and are left out.
Values solver_correction(const FaceSide& interior, const FaceSide& exterior,
                         const tnsr::i<DataVector, 3, Frame::Inertial>& normal,
                         const size_t pt,
                         const gsl::not_null<size_t*> five_wave_points) {
  const std::array<double, 3> n{
      {get<0>(normal)[pt], get<1>(normal)[pt], get<2>(normal)[pt]}};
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
  const std::array<double, 3> second{{n[1] * first[2] - n[2] * first[1],
                                      n[2] * first[0] - n[0] * first[2],
                                      n[0] * first[1] - n[1] * first[0]}};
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
  const auto state = [&pt, &components](const FaceSide& side) {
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
  };
  const double b_n_interior = components(interior.magnetic_field)[0];
  const double b_n_exterior = components(exterior.magnetic_field)[0];
  const double phi_interior = get(interior.divergence_cleaning_field)[pt];
  const double phi_exterior = get(exterior.divergence_cleaning_field)[pt];
  const double normal_field =
      0.5 * (b_n_interior + b_n_exterior + phi_interior - phi_exterior);
  const double normal_field_flux =
      0.5 * (phi_interior + phi_exterior - (b_n_exterior - b_n_interior));
  srmhd::StateVector flux{};
  {
    const ScopedFpeState disable_fpes(false);
    const hlld::Result result =
        hlld::hlld_flux(make_not_null(&flux), state(interior), state(exterior),
                        normal_field, adiabatic_index, 0.0);
    if (result.outcome == hlld::Outcome::FiveWave) {
      ++*five_wave_points;
    }
  }
  Values result{};
  result.fill(std::numeric_limits<double>::signaling_NaN());
  result[0] = flux[srmhd::density_index];
  result[2] = flux[srmhd::energy_index];
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(result, 3 + i) =
        flux[srmhd::normal_momentum_index] * gsl::at(n, i) +
        flux[srmhd::first_transverse_momentum_index] * gsl::at(first, i) +
        flux[srmhd::second_transverse_momentum_index] * gsl::at(second, i);
    gsl::at(result, 6 + i) =
        normal_field_flux * gsl::at(n, i) +
        flux[srmhd::first_transverse_field_index] * gsl::at(first, i) +
        flux[srmhd::second_transverse_field_index] * gsl::at(second, i);
  }
  return result;
}

// The two frames give the same flux to round-off unless the iteration stops
// one step earlier or later in one of them.
void check_solver(const Values& correction, const Values& expected) {
  const Approx solver_approx = Approx::custom().epsilon(1.0e-8).scale(1.0);
  for (const size_t k : {0_st, 2_st, 3_st, 4_st, 5_st, 6_st, 7_st, 8_st}) {
    CAPTURE(k);
    CHECK(gsl::at(correction, k) == solver_approx(gsl::at(expected, k)));
  }
}

// The HLL flux of D with the fast-magnetosonic bounds, from the packaged data.
DataVector hll_density_flux(const PackageData& interior,
                            const PackageData& exterior) {
  const size_t num_points = get(get<Tags::TildeD>(interior)).size();
  DataVector result{num_points};
  for (size_t pt = 0; pt < num_points; ++pt) {
    const double fast_max =
        std::max({0.0, get(get<Hlld::FastOutgoingCharSpeed>(interior))[pt],
                  -get(get<Hlld::FastIngoingCharSpeed>(exterior))[pt]});
    const double fast_min =
        std::min({0.0, get(get<Hlld::FastIngoingCharSpeed>(interior))[pt],
                  -get(get<Hlld::FastOutgoingCharSpeed>(exterior))[pt]});
    result[pt] =
        (fast_max *
             get(get<::Tags::NormalDotFlux<Tags::TildeD>>(interior))[pt] +
         fast_min *
             get(get<::Tags::NormalDotFlux<Tags::TildeD>>(exterior))[pt] +
         fast_max * fast_min *
             (get(get<Tags::TildeD>(exterior))[pt] -
              get(get<Tags::TildeD>(interior))[pt])) /
        (fast_max - fast_min);
  }
  return result;
}

// ---------------------------------------------------------------------------
// Flat faces.
// ---------------------------------------------------------------------------

// On a flat face with data that belong to each other:
// - the fluxes of D, tau, S and B change sign under the exchange of the two
//   sides to the last bit, and those of Ye and Phi to round-off;
// - the strong form is the weak form minus the interior's normal flux;
// - the fluxes are those of the solver's function for the two states in an
//   orthonormal frame of the face, with the state of the divergence cleaning
//   pair's fan as the normal field;
// - the Python reference gives the same fluxes.
void test_flat_faces(const gsl::not_null<std::mt19937*> generator) {
  const size_t num_points = 5;
  const Hlld correction{1.0e-30, 1.0e-8};
  size_t five_wave_points = 0;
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
      CHECK(get(get<Tags::TildeD>(weak))[pt] ==
            -get(get<Tags::TildeD>(swapped))[pt]);
      CHECK(get(get<Tags::TildeTau>(weak))[pt] ==
            -get(get<Tags::TildeTau>(swapped))[pt]);
      CHECK(get(get<Tags::TildeYe>(weak))[pt] ==
            approx(-get(get<Tags::TildeYe>(swapped))[pt]));
      CHECK(get(get<Tags::TildePhi>(weak))[pt] ==
            approx(-get(get<Tags::TildePhi>(swapped))[pt]));
      CHECK(get(get<Tags::TildeD>(strong))[pt] ==
            approx(get(get<Tags::TildeD>(weak))[pt] -
                   get(get<::Tags::NormalDotFlux<Tags::TildeD>>(
                       packaged_interior))[pt]));
      CHECK(get(get<Tags::TildeYe>(strong))[pt] ==
            approx(get(get<Tags::TildeYe>(weak))[pt] -
                   get(get<::Tags::NormalDotFlux<Tags::TildeYe>>(
                       packaged_interior))[pt]));
      for (size_t i = 0; i < 3; ++i) {
        CHECK(get<Tags::TildeS<Frame::Inertial>>(weak).get(i)[pt] ==
              -get<Tags::TildeS<Frame::Inertial>>(swapped).get(i)[pt]);
        CHECK(get<Tags::TildeB<Frame::Inertial>>(weak).get(i)[pt] ==
              -get<Tags::TildeB<Frame::Inertial>>(swapped).get(i)[pt]);
        CHECK(get<Tags::TildeB<Frame::Inertial>>(strong).get(i)[pt] ==
              approx(get<Tags::TildeB<Frame::Inertial>>(weak).get(i)[pt] -
                     get<::Tags::NormalDotFlux<Tags::TildeB<Frame::Inertial>>>(
                         packaged_interior)
                         .get(i)[pt]));
      }

      if (which < 6) {
        // The reference on the faces along the axes, where the choice of the
        // orientation meets components that are exactly zero (the strong form
        // is checked against the weak one above, and against the reference by
        // the helper below). The reference runs the same iteration; a few
        // orders above round-off are left for a step that amplifies it.
        const Approx reference_approx =
            Approx::custom().epsilon(1.0e-9).scale(1.0);
        const auto reference = python_boundary_terms(
            packaged_interior, packaged_exterior, pt, false);
        CHECK(get(get<Tags::TildeD>(weak))[pt] ==
              reference_approx(get(std::get<0>(reference))));
        CHECK(get(get<Tags::TildeYe>(weak))[pt] ==
              reference_approx(get(std::get<1>(reference))));
        CHECK(get(get<Tags::TildeTau>(weak))[pt] ==
              reference_approx(get(std::get<2>(reference))));
        CHECK(get(get<Tags::TildePhi>(weak))[pt] ==
              reference_approx(get(std::get<5>(reference))));
        for (size_t i = 0; i < 3; ++i) {
          CHECK(get<Tags::TildeS<Frame::Inertial>>(weak).get(i)[pt] ==
                reference_approx(std::get<3>(reference).get(i)));
          CHECK(get<Tags::TildeB<Frame::Inertial>>(weak).get(i)[pt] ==
                reference_approx(std::get<4>(reference).get(i)));
        }
      }

      const auto expected = solver_correction(interior, exterior, normal, pt,
                                              make_not_null(&five_wave_points));
      check_solver(values(weak, pt), expected);
    }
  }
  // the five-wave fan was found at some of the points
  CHECK(five_wave_points > 0);
}

// The same state on both sides: the strong-form correction vanishes, to the
// tolerance of the iteration.
void test_uniform_state(const gsl::not_null<std::mt19937*> generator) {
  const size_t num_points = 5;
  const Hlld correction{1.0e-30, 1.0e-8};
  for (size_t which = 0; which < 10; ++which) {
    const auto normal = some_normal(generator, num_points, which);
    const FaceSide side = random_side(generator, num_points);
    const Corrections strong =
        solve(correction, side, side, normal, dg::Formulation::StrongInertial);
    const Approx solver_approx = Approx::custom().epsilon(1.0e-5).scale(1.0);
    for (size_t pt = 0; pt < num_points; ++pt) {
      CAPTURE(which);
      CAPTURE(pt);
      CHECK(get(get<Tags::TildeD>(strong))[pt] == solver_approx(0.0));
      CHECK(get(get<Tags::TildeYe>(strong))[pt] == approx(0.0));
      CHECK(get(get<Tags::TildeTau>(strong))[pt] == solver_approx(0.0));
      CHECK(get(get<Tags::TildePhi>(strong))[pt] == approx(0.0));
      for (size_t i = 0; i < 3; ++i) {
        CHECK(get<Tags::TildeS<Frame::Inertial>>(strong).get(i)[pt] ==
              solver_approx(0.0));
        CHECK(get<Tags::TildeB<Frame::Inertial>>(strong).get(i)[pt] ==
              solver_approx(0.0));
      }
    }
  }
}

// The points that keep the HLL flux, and the solver's flux at the others.
void test_points_without_the_solver(
    const gsl::not_null<std::mt19937*> generator) {
  const size_t num_points = 5;
  const Hlld correction{1.0e-30, 1.0e-8};
  const auto normal = some_normal(generator, num_points, 7);
  // The HLL flux of the whole field with the light-speed bounds
  const auto hll_field_flux = [](const PackageData& interior,
                                 const PackageData& exterior, const size_t i) {
    using field_flux_tag = ::Tags::NormalDotFlux<Tags::TildeB<Frame::Inertial>>;
    DataVector result{num_points};
    for (size_t pt = 0; pt < num_points; ++pt) {
      const double light_max =
          std::max({0.0, get(get<Hlld::LargestOutgoingCharSpeed>(interior))[pt],
                    -get(get<Hlld::LargestIngoingCharSpeed>(exterior))[pt]});
      const double light_min =
          std::min({0.0, get(get<Hlld::LargestIngoingCharSpeed>(interior))[pt],
                    -get(get<Hlld::LargestOutgoingCharSpeed>(exterior))[pt]});
      result[pt] =
          (light_max * get<field_flux_tag>(interior).get(i)[pt] +
           light_min * get<field_flux_tag>(exterior).get(i)[pt] +
           light_max * light_min *
               (get<Tags::TildeB<Frame::Inertial>>(exterior).get(i)[pt] -
                get<Tags::TildeB<Frame::Inertial>>(interior).get(i)[pt])) /
          (light_max - light_min);
    }
    return result;
  };
  {
    INFO("a lapse that is not positive: the frame cannot be built");
    const FaceSide interior = random_side(generator, num_points);
    const FaceSide exterior = random_side(generator, num_points);
    PackageData packaged_interior{num_points};
    PackageData packaged_exterior{num_points};
    package(make_not_null(&packaged_interior), correction, interior, normal);
    package(make_not_null(&packaged_exterior), correction, exterior,
            negated(normal));
    get(get<Hlld::InterfaceLapse>(packaged_interior)) = -0.5;
    get(get<Hlld::InterfaceLapse>(packaged_exterior)) = 0.5;
    const Corrections weak =
        boundary_terms(correction, packaged_interior, packaged_exterior,
                       dg::Formulation::WeakInertial);
    CHECK_ITERABLE_APPROX(
        get(get<Tags::TildeD>(weak)),
        hll_density_flux(packaged_interior, packaged_exterior));
    for (size_t i = 0; i < 3; ++i) {
      CHECK_ITERABLE_APPROX(
          get<Tags::TildeB<Frame::Inertial>>(weak).get(i),
          hll_field_flux(packaged_interior, packaged_exterior, i));
    }
  }
  {
    INFO("a side below the density cutoff");
    FaceSide interior = random_side(generator, num_points);
    const FaceSide exterior = random_side(generator, num_points);
    get(interior.rest_mass_density) = 1.0e-9;
    get(interior.pressure) =
        get(interior.rest_mass_density) * get(interior.temperature);
    complete(make_not_null(&interior));
    PackageData packaged_interior{num_points};
    PackageData packaged_exterior{num_points};
    package(make_not_null(&packaged_interior), correction, interior, normal);
    package(make_not_null(&packaged_exterior), correction, exterior,
            negated(normal));
    const Corrections weak =
        boundary_terms(correction, packaged_interior, packaged_exterior,
                       dg::Formulation::WeakInertial);
    CHECK_ITERABLE_APPROX(
        get(get<Tags::TildeD>(weak)),
        hll_density_flux(packaged_interior, packaged_exterior));
  }
  {
    INFO("a pressure that is not positive, at one point");
    const FaceSide interior = random_side(generator, num_points);
    const FaceSide exterior = random_side(generator, num_points);
    PackageData packaged_interior{num_points};
    PackageData packaged_exterior{num_points};
    package(make_not_null(&packaged_interior), correction, interior, normal);
    package(make_not_null(&packaged_exterior), correction, exterior,
            negated(normal));
    get(get<hydro::Tags::Pressure<DataVector>>(packaged_exterior))[2] = -1.0;
    const Corrections weak =
        boundary_terms(correction, packaged_interior, packaged_exterior,
                       dg::Formulation::WeakInertial);
    CHECK(get(get<Tags::TildeD>(weak))[2] ==
          approx(hll_density_flux(packaged_interior, packaged_exterior)[2]));
    size_t unused_count = 0;
    for (const size_t pt : {0_st, 1_st, 3_st, 4_st}) {
      CAPTURE(pt);
      check_solver(values(weak, pt),
                   solver_correction(interior, exterior, normal, pt,
                                     make_not_null(&unused_count)));
    }
  }
  {
    INFO("a speed above the speed of light, at one point");
    const FaceSide interior = random_side(generator, num_points);
    const FaceSide exterior = random_side(generator, num_points);
    PackageData packaged_interior{num_points};
    PackageData packaged_exterior{num_points};
    package(make_not_null(&packaged_interior), correction, interior, normal);
    package(make_not_null(&packaged_exterior), correction, exterior,
            negated(normal));
    auto& velocity =
        get<hydro::Tags::SpatialVelocity<DataVector, 3>>(packaged_interior);
    velocity.get(0)[3] = 0.8;
    velocity.get(1)[3] = 0.7;
    velocity.get(2)[3] = 0.0;
    const Corrections weak =
        boundary_terms(correction, packaged_interior, packaged_exterior,
                       dg::Formulation::WeakInertial);
    CHECK(get(get<Tags::TildeD>(weak))[3] ==
          approx(hll_density_flux(packaged_interior, packaged_exterior)[3]));
    size_t unused_count = 0;
    for (const size_t pt : {0_st, 1_st, 2_st, 4_st}) {
      CAPTURE(pt);
      check_solver(values(weak, pt),
                   solver_correction(interior, exterior, normal, pt,
                                     make_not_null(&unused_count)));
    }
  }
}

// ---------------------------------------------------------------------------
// Curved faces: the limiting cases of the frame.
// ---------------------------------------------------------------------------

// A lapse alone (gamma = delta, beta = 0) rescales time: the boundary
// correction at the lapse alpha is alpha times the one in flat space.
void test_lapse_rescaling(const gsl::not_null<std::mt19937*> generator) {
  const size_t num_points = 5;
  const Hlld correction{1.0e-30, 1.0e-8};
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
      check_close(scaled, values(flat, pt), 1.0e-10, "lapse");
    }
  }
}

// A uniform state on a curved face (a constant metric, any lapse, a normal
// shift that moves the face inside or outside the light cone): the numerical
// flux is the physical flux, and the strong-form correction vanishes to the
// tolerance of the iteration.
void test_curved_uniform_state(const gsl::not_null<std::mt19937*> generator) {
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  const Hlld correction{1.0e-30, 1.0e-8};
  for (size_t trial = 0; trial < 16; ++trial) {
    CAPTURE(trial);
    Geometry geometry{};
    geometry.metric = random_metric(generator, 0.35);
    geometry.lapse = 0.3 + unit(*generator);
    const auto normal = unit_normal(geometry, random_direction(generator));
    // beta = s n^i, so that w = s / alpha, up to |w| = 1.6
    const double s = (2.0 * unit(*generator) - 1.0) * 1.6 * geometry.lapse;
    const std::array<double, 3> normal_vector = raised(geometry, normal);
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(geometry.shift, i) = s * gsl::at(normal_vector, i);
    }
    CAPTURE(s / geometry.lapse);
    const FaceSide side = random_side(generator, 1, geometry);
    PackageData packaged_interior{1};
    package(make_not_null(&packaged_interior), correction, side, normal);
    const Corrections weak =
        solve(correction, side, side, normal, dg::Formulation::WeakInertial);
    // The root's residual is below 1e-12, so a uniform state is reproduced
    // inside the fan far below this tolerance.
    check_close(values(weak, 0), normal_fluxes(packaged_interior, 0), 1.0e-4,
                "weak");
    const Corrections strong =
        solve(correction, side, side, normal, dg::Formulation::StrongInertial);
    const double scale =
        std::max(1.0, largest_magnitude(normal_fluxes(packaged_interior, 0)));
    CHECK(largest_magnitude(values(strong, 0)) <= 1.0e-4 * scale);
  }
}

// Minkowski space in linear coordinates x^k = A^k_i (x'^i + beta'^i t), with
// t_inertial = alpha t and a tangential shift (beta'^i n'_i = 0): the
// numerical flux maps back to the flux of the inertial states in flat space,
// G'(D) = alpha |det A| G(D), G'(S_j) = alpha |det A| A^k_j G(S_k),
// G'(B^j) = alpha |det A| (A^-1)^j_k G(B^k). This reaches the fan on a face
// that is not flat in its coordinates.
void test_minkowski_in_linear_coordinates(
    const gsl::not_null<std::mt19937*> generator) {
  std::uniform_real_distribution<double> symmetric(-1.0, 1.0);
  const Hlld correction{1.0e-30, 1.0e-8};
  for (size_t trial = 0; trial < 16; ++trial) {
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
    const Matrix a_inverse = inverse_of(a);
    const double abs_det = std::abs(determinant_of(a));
    const Geometry inertial{};
    const auto normal = unit_normal(inertial, random_direction(generator));
    const FaceSide interior = random_side(generator, 1);
    const FaceSide exterior = random_side(generator, 1);

    // gamma'_ij = A^k_i A^k_j, n'_i = A^k_i n_k; v' = A^-1 v, B' = A^-1 B.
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
    // A tangential shift: beta'^i n'_i = 0.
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
    Values expected{};
    expected[0] = scale * flat[0];
    expected[1] = scale * flat[1];
    expected[2] = scale * flat[2];
    expected[9] = scale * flat[9];
    for (size_t j = 0; j < 3; ++j) {
      for (size_t k = 0; k < 3; ++k) {
        gsl::at(expected, 3 + j) +=
            scale * gsl::at(gsl::at(a, k), j) * gsl::at(flat, 3 + k);
        gsl::at(expected, 6 + j) +=
            scale * gsl::at(gsl::at(a_inverse, j), k) * gsl::at(flat, 6 + k);
      }
    }
    check_close(in_primed, expected, 1.0e-9, "Minkowski");
  }
}

// A pure shift (alpha = 1, gamma = delta): tangential, it changes nothing;
// normal, it translates the fan, so the correction is continuous in the
// shift and, once the face is outside the light cone, the upwind side's
// physical flux. The same face on a moving flat mesh with v_g = beta gives
// the same correction.
void test_shift_and_mesh_velocity(
    const gsl::not_null<std::mt19937*> generator) {
  const Hlld correction{1.0e-30, 1.0e-8};
  for (size_t trial = 0; trial < 3; ++trial) {
    CAPTURE(trial);
    const Geometry flat{};
    const auto normal = unit_normal(flat, random_direction(generator));
    const std::array<double, 3> n{
        {get<0>(normal)[0], get<1>(normal)[0], get<2>(normal)[0]}};
    const FaceSide interior = random_side(generator, 1);
    const FaceSide exterior = random_side(generator, 1);
    const auto with_geometry = [](const FaceSide& side,
                                  const Geometry& geometry) {
      FaceSide result = side;
      result.geometry = geometry;
      complete(make_not_null(&result));
      return result;
    };
    const auto correction_with = [&](const Geometry& geometry) {
      return values(solve(correction, with_geometry(interior, geometry),
                          with_geometry(exterior, geometry), normal,
                          dg::Formulation::WeakInertial),
                    0);
    };
    const Values in_flat_space = correction_with(flat);

    auto tangent = random_direction(generator);
    const double along_normal =
        tangent[0] * n[0] + tangent[1] * n[1] + tangent[2] * n[2];
    Geometry tangential = flat;
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(tangential.shift, i) =
          0.4 * (gsl::at(tangent, i) - along_normal * gsl::at(n, i));
    }
    check_close(correction_with(tangential), in_flat_space, 1.0e-10,
                "tangential shift");

    Values previous{};
    // The shifts -1.39, -1.37, ..., 1.39. The light cone |s| = 1 lies half a
    // step from the nearest ones: on a shift within round-off of it, the side
    // the class takes depends on how beta^i n_i rounds.
    constexpr size_t num_shifts = 140;
    const double step = 0.02;
    for (size_t j = 0; j < num_shifts; ++j) {
      const double s = -1.39 + step * static_cast<double>(j);
      CAPTURE(s);
      Geometry shifted = flat;
      for (size_t i = 0; i < 3; ++i) {
        gsl::at(shifted.shift, i) = s * gsl::at(n, i);
      }
      const Values g = correction_with(shifted);
      // Where the face crosses the light cone, the normal field handed to the
      // solver switches from the middle state of the divergence cleaning
      // pair's fan to the upwind side's own (at |beta^i n_i| = alpha exactly,
      // the upwind side's), and the correction jumps there.
      const double previous_s = s - step;
      const bool crosses_light_cone =
          (std::abs(s) - 1.0) * (std::abs(previous_s) - 1.0) <= 0.0;
      if (j > 0 and not crosses_light_cone) {
        double jump = 0.0;
        for (size_t k = 0; k < g.size(); ++k) {
          jump = std::max(jump, std::abs(gsl::at(g, k) - gsl::at(previous, k)));
        }
        CAPTURE(jump);
        CHECK(jump <= 50.0 * step * std::max(1.0, largest_magnitude(g)));
      }
      previous = g;
      if (std::abs(s) > 1.05) {
        // For s < -1 the face is left of the fan (the interior's flux), for
        // s > 1 right of it (the exterior's, packaged along -n).
        PackageData packaged{1};
        if (s < 0.0) {
          package(make_not_null(&packaged), correction,
                  with_geometry(interior, shifted), normal);
          check_close(g, normal_fluxes(packaged, 0), 1.0e-10,
                      "beyond the light cone");
        } else {
          package(make_not_null(&packaged), correction,
                  with_geometry(exterior, shifted), negated(normal));
          Values expected = normal_fluxes(packaged, 0);
          for (double& x : expected) {
            x = -x;
          }
          check_close(g, expected, 1.0e-10, "beyond the light cone");
        }
      }
      if (j % 20 == 0) {
        Geometry moving = flat;
        moving.mesh_velocity = shifted.shift;
        const Values on_moving_mesh = correction_with(moving);
        check_close(on_moving_mesh, g, 1.0e-12, "moving mesh");
      }
    }
  }
}

// Conservation on faces of the Kerr-Schild slice of Schwarzschild (M = 1),
// outside the horizon (r = 6) and inside it (r = 1.5, where a radial face
// moves faster than light through the frame of the normal observer): the
// corrections of the two elements sharing a face are opposite, to the last
// bit for D, tau, S and B where the face is solved.
void test_kerr_schild_conservation(
    const gsl::not_null<std::mt19937*> generator) {
  const Hlld correction{1.0e-30, 1.0e-8};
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

// Discrete conservation by construction on random curved faces: the two
// elements sharing a face hand the solver the same problem, so the fluxes of
// D, tau, S and B change sign under the exchange of the sides to the last
// bit.
void test_canonical_orientation(const gsl::not_null<std::mt19937*> generator) {
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  const Hlld correction{1.0e-30, 1.0e-8};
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
    Values minus_from_right = from_right;
    for (double& component : minus_from_right) {
      component = -component;
    }
    check_close(from_left, minus_from_right, 1.0e-13, "swap");
  }
}

// On a curved face a side at or below LightSpeedDensityCutoff keeps the HLL
// flux, which is conservative; just above it the solver is used.
void test_curved_density_cutoff(const gsl::not_null<std::mt19937*> generator) {
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  const Hlld correction{1.0e-30, 1.0e-8};
  for (size_t trial = 0; trial < 8; ++trial) {
    CAPTURE(trial);
    Geometry geometry{};
    geometry.metric = random_metric(generator, 0.3);
    geometry.lapse = 0.4 + unit(*generator);
    for (double& component : geometry.shift) {
      component = 0.3 * (2.0 * unit(*generator) - 1.0);
    }
    const auto normal = unit_normal(geometry, random_direction(generator));
    const FaceSide left = random_side(generator, 1, geometry);
    FaceSide thin = random_side(generator, 1, geometry);
    get(thin.rest_mass_density) = 0.5e-8;
    get(thin.pressure) = get(thin.rest_mass_density) * get(thin.temperature);
    complete(make_not_null(&thin));

    const auto package_pair = [&correction, &normal](const FaceSide& interior,
                                                     const FaceSide& exterior) {
      std::pair<PackageData, PackageData> result{PackageData{1},
                                                 PackageData{1}};
      package(make_not_null(&result.first), correction, interior, normal);
      package(make_not_null(&result.second), correction, exterior,
              negated(normal));
      return result;
    };
    const auto below = package_pair(left, thin);
    const Values from_left =
        values(boundary_terms(correction, below.first, below.second,
                              dg::Formulation::WeakInertial),
               0);
    const Values from_thin =
        values(solve(correction, thin, left, negated(normal),
                     dg::Formulation::WeakInertial),
               0);
    CHECK(from_left[0] ==
          approx(hll_density_flux(below.first, below.second)[0]));
    Values minus_from_thin = from_thin;
    for (double& component : minus_from_thin) {
      component = -component;
    }
    check_close(from_left, minus_from_thin, 1.0e-10, "cutoff conservation");
  }
  // Just above the cutoff the point is the solver's: on a flat face the
  // class's flux is that of the solver in a frame of the test's own. A cutoff
  // of 0.3 keeps the two states' jump moderate, so that the solver's iteration
  // ends in the same way in both frames.
  const Hlld high_cutoff{1.0e-30, 0.3};
  for (size_t trial = 0; trial < 8; ++trial) {
    CAPTURE(trial);
    const auto normal = some_normal(generator, 1, 7);
    const FaceSide left = random_side(generator, 1);
    FaceSide above = random_side(generator, 1);
    get(above.rest_mass_density) = 0.4;
    get(above.pressure) = get(above.rest_mass_density) * get(above.temperature);
    complete(make_not_null(&above));
    size_t unused_count = 0;
    check_solver(values(solve(high_cutoff, left, above, normal,
                              dg::Formulation::WeakInertial),
                        0),
                 solver_correction(left, above, normal, 0,
                                   make_not_null(&unused_count)));
  }
}
}  // namespace

SPECTRE_TEST_CASE("Unit.GrMhd.ValenciaDivClean.BoundaryCorrections.Hlld",
                  "[Unit][GrMhd]") {
  PUPable_reg(grmhd::ValenciaDivClean::BoundaryCorrections::Hlld);
  const pypp::SetupLocalPythonEnvironment local_python_env{
      "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections"};
  MAKE_GENERATOR(gen);
  test_flat_faces(make_not_null(&gen));
  test_uniform_state(make_not_null(&gen));
  test_points_without_the_solver(make_not_null(&gen));
  test_lapse_rescaling(make_not_null(&gen));
  test_curved_uniform_state(make_not_null(&gen));
  test_minkowski_in_linear_coordinates(make_not_null(&gen));
  test_shift_and_mesh_velocity(make_not_null(&gen));
  test_kerr_schild_conservation(make_not_null(&gen));
  test_canonical_orientation(make_not_null(&gen));
  test_curved_density_cutoff(make_not_null(&gen));

  using system = grmhd::ValenciaDivClean::System;
  const tuples::TaggedTuple<hydro::Tags::GrmhdEquationOfState> volume_data{
      EquationsOfState::IdealFluid<true>{adiabatic_index}.promote_to_3d_eos()};
  const Mesh<2> face_mesh{3, Spectral::Basis::Legendre,
                          Spectral::Quadrature::Gauss};

  // A curved background, with and without a moving mesh. The helper fills the
  // conserved variables, the fluxes and the primitive variables with
  // independent random values, and the solver builds its fluxes from the
  // primitive variables, so the helper's check of a zero correction for a
  // smooth solution cannot hold; the curved tests above check it with data
  // that belong to each other. The exterior's spatial metric is the
  // interior's scaled by a random factor in [0.999, 1).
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
      make_not_null(&gen), Hlld{1.0e-30, 1.0e-8}, face_mesh, volume_data,
      ranges_curved, helpers::ZeroOnSmoothSolution::No);
  // The iteration of the reference and of the solver agree to round-off on
  // such states; a few orders are left for a step that amplifies it.
  helpers::test_boundary_correction_with_python<system,
                                                tmpl::list<ConvertIdealGas>>(
      make_not_null(&gen), "Hlld", "dg_package_data", "dg_boundary_terms",
      Hlld{1.0e-30, 1.0e-8}, face_mesh, volume_data, ranges_curved, 1.0e-9);

  // Flat space on the interior. The helper adds one to the random spatial
  // metric, scales it by 0.005 and adds the identity, so the range -1 gives
  // the flat metric there; the exterior's is that scaled by a random factor
  // in [0.999, 1). test_flat_faces compares with the Python reference on
  // faces that are flat on both sides.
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
      make_not_null(&gen), Hlld{1.0e-30, 1.0e-8}, face_mesh, volume_data,
      ranges_flat, helpers::ZeroOnSmoothSolution::No);
  helpers::test_boundary_correction_with_python<system,
                                                tmpl::list<ConvertIdealGas>>(
      make_not_null(&gen), "Hlld", "dg_package_data", "dg_boundary_terms",
      Hlld{1.0e-30, 1.0e-8}, face_mesh, volume_data, ranges_flat, 1.0e-9);

  // Flat space with points on both sides of the density cutoff. The
  // temperature is scaled up with the inverse density, so that the pressure
  // is of order one, as in the calls above: at a pressure of order 1e-9 the
  // class and the reference, whose arithmetic rounds differently, can end the
  // solver's iteration in different ways.
  const tuples::TaggedTuple<
      helpers::Tags::Range<gr::Tags::Lapse<DataVector>>,
      helpers::Tags::Range<gr::Tags::Shift<DataVector, 3>>,
      helpers::Tags::Range<gr::Tags::SpatialMetric<DataVector, 3>>,
      helpers::Tags::Range<hydro::Tags::RestMassDensity<DataVector>>,
      helpers::Tags::Range<hydro::Tags::SpatialVelocity<DataVector, 3>>,
      helpers::Tags::Range<hydro::Tags::Temperature<DataVector>>>
      ranges_flat_atmosphere{std::array{1.0, 1.0},   std::array{0.0, 0.0},
                             std::array{-1.0, -1.0}, std::array{1.0e-9, 1.0e-7},
                             std::array{-0.3, 0.3},  std::array{0.5e8, 1.5e8}};
  helpers::test_boundary_correction_with_python<system,
                                                tmpl::list<ConvertIdealGas>>(
      make_not_null(&gen), "Hlld", "dg_package_data", "dg_boundary_terms",
      Hlld{1.0e-30, 1.0e-8}, face_mesh, volume_data, ranges_flat_atmosphere,
      1.0e-9);

  const auto created =
      TestHelpers::test_factory_creation<evolution::BoundaryCorrection, Hlld>(
          "Hlld:\n"
          "  MagneticFieldMagnitudeForHydro: 1.0e-30\n"
          "  LightSpeedDensityCutoff: 1.0e-8\n");
  helpers::test_boundary_correction_conservation<system>(
      make_not_null(&gen), dynamic_cast<const Hlld&>(*created), face_mesh,
      volume_data, ranges_flat, helpers::ZeroOnSmoothSolution::No);

  CHECK_FALSE(Hlld{1.0e-30, 1.0e-8} != Hlld{1.0e-30, 1.0e-8});
  CHECK(Hlld{1.0e-30, 1.0e-8} != Hlld{2.0e-30, 1.0e-8});
  CHECK(Hlld{1.0e-30, 1.0e-8} != Hlld{1.0e-30, 2.0e-8});
}
