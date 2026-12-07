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
#include <utility>

#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/EagerMath/DeterminantAndInverse.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/FaceRoutine.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/Hll.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/SpecialRelativisticMhd.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/ConservativeFromPrimitive.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Fluxes.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "Framework/TestHelpers.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/EquationOfState.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/IdealFluid.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Literals.hpp"
#include "Utilities/TMPL.hpp"

namespace {
namespace FaceRoutine_detail =
    grmhd::ValenciaDivClean::BoundaryCorrections::FaceRoutine_detail;
namespace srmhd = grmhd::ValenciaDivClean::SpecialRelativisticMhd_detail;
using Hll = grmhd::ValenciaDivClean::BoundaryCorrections::Hll;
namespace Tags = grmhd::ValenciaDivClean::Tags;
using Matrix = std::array<std::array<double, 3>, 3>;

constexpr double adiabatic_index = 5.0 / 3.0;
constexpr size_t num_points = 5;

// The HLL flux of the fan between the fast-magnetosonic bounds of the two
// states, on the ray of the face: the flux of `Hll` in the frame of the normal
// observer.
class HllKernel final : public FaceRoutine_detail::Kernel {
 public:
  void solve(const gsl::not_null<srmhd::StateVector*> flux,
             const srmhd::PrimitiveState& left,
             const srmhd::PrimitiveState& right,
             const double normal_magnetic_field,
             const double /*adiabatic_index*/,
             const double ray_speed) const override {
    srmhd::StateVector u_left{};
    srmhd::StateVector f_left{};
    srmhd::StateVector u_right{};
    srmhd::StateVector f_right{};
    srmhd::state_and_flux(make_not_null(&u_left), make_not_null(&f_left), left,
                          normal_magnetic_field);
    srmhd::state_and_flux(make_not_null(&u_right), make_not_null(&f_right),
                          right, normal_magnetic_field);
    const auto bounds_left =
        srmhd::fast_speed_bounds(left, normal_magnetic_field);
    const auto bounds_right =
        srmhd::fast_speed_bounds(right, normal_magnetic_field);
    REQUIRE(bounds_left.has_value());
    REQUIRE(bounds_right.has_value());
    // The fan seen from the ray: the speeds and the fluxes F - w U relative
    // to it, with the ray itself as the speed zero of Hll.
    const double right_speed = std::max(
        0.0, std::max((*bounds_left)[1], (*bounds_right)[1]) - ray_speed);
    const double left_speed = std::min(
        0.0, std::min((*bounds_left)[0], (*bounds_right)[0]) - ray_speed);
    for (size_t k = 0; k < srmhd::number_of_components; ++k) {
      gsl::at(f_left, k) -= ray_speed * gsl::at(u_left, k);
      gsl::at(f_right, k) -= ray_speed * gsl::at(u_right, k);
    }
    *flux = srmhd::hll_flux(u_left, f_left, u_right, f_right, left_speed,
                            right_speed);
  }
};

// The left state's own flux on the ray, a solver that is not symmetric in the
// two states.
class LeftStateKernel final : public FaceRoutine_detail::Kernel {
 public:
  void solve(const gsl::not_null<srmhd::StateVector*> flux,
             const srmhd::PrimitiveState& left,
             const srmhd::PrimitiveState& /*right*/,
             const double normal_magnetic_field,
             const double /*adiabatic_index*/,
             const double ray_speed) const override {
    srmhd::StateVector u_left{};
    srmhd::state_and_flux(make_not_null(&u_left), flux, left,
                          normal_magnetic_field);
    for (size_t k = 0; k < srmhd::number_of_components; ++k) {
      gsl::at(*flux, k) -= ray_speed * gsl::at(u_left, k);
    }
  }
};

// A solver that never finds a flux.
class NotFiniteKernel final : public FaceRoutine_detail::Kernel {
 public:
  void solve(const gsl::not_null<srmhd::StateVector*> flux,
             const srmhd::PrimitiveState& /*left*/,
             const srmhd::PrimitiveState& /*right*/,
             const double /*normal_magnetic_field*/,
             const double /*adiabatic_index*/,
             const double /*ray_speed*/) const override {
    flux->fill(std::numeric_limits<double>::quiet_NaN());
  }
};

// The geometry of a face, the same on both sides and at every point.
struct Geometry {
  double lapse = 1.0;
  std::array<double, 3> shift{};
  Matrix metric{{{{1.0, 0.0, 0.0}}, {{0.0, 1.0, 0.0}}, {{0.0, 0.0, 1.0}}}};
  std::array<double, 3> mesh_velocity{};
  // The interior's outward unit normal covector.
  std::array<double, 3> normal{{1.0, 0.0, 0.0}};
};

// One side of a face: the primitive variables of the ideal gas, the conserved
// variables and fluxes that belong to them, and what the routine reads beside
// Hll's packaged data.
struct FaceSide {
  Scalar<DataVector> rest_mass_density{num_points, 0.0};
  Scalar<DataVector> electron_fraction{num_points, 0.0};
  Scalar<DataVector> temperature{num_points, 0.0};
  Scalar<DataVector> specific_internal_energy{num_points, 0.0};
  Scalar<DataVector> pressure{num_points, 0.0};
  Scalar<DataVector> sound_speed_squared{num_points, 0.0};
  tnsr::I<DataVector, 3, Frame::Inertial> spatial_velocity{num_points, 0.0};
  tnsr::I<DataVector, 3, Frame::Inertial> magnetic_field{num_points, 0.0};
  Scalar<DataVector> divergence_cleaning_field{num_points, 0.0};
  Scalar<DataVector> lapse{num_points, 0.0};
  tnsr::I<DataVector, 3, Frame::Inertial> shift{num_points, 0.0};
  tnsr::ii<DataVector, 3, Frame::Inertial> spatial_metric{num_points, 0.0};
  tnsr::i<DataVector, 3, Frame::Inertial> normal_covector{num_points, 0.0};
  Scalar<DataVector> shift_plus_mesh_velocity_dot_normal{num_points, 0.0};
  Variables<Hll::dg_package_field_tags> packaged{num_points};
};

// Fill a side's geometry and packaged data from its primitive variables, with
// `orientation` +1 for the interior and -1 for the exterior, packaged with
// `light_speed_density_cutoff` as Hll's density cutoff.
void complete(const gsl::not_null<FaceSide*> side, const Geometry& geometry,
              const double orientation,
              const double light_speed_density_cutoff = 1.0e-12) {
  const auto equation_of_state =
      EquationsOfState::IdealFluid<true>{adiabatic_index}.promote_to_3d_eos();
  get(side->lapse) = geometry.lapse;
  for (size_t i = 0; i < 3; ++i) {
    side->shift.get(i) = gsl::at(geometry.shift, i);
    side->normal_covector.get(i) = orientation * gsl::at(geometry.normal, i);
    for (size_t j = i; j < 3; ++j) {
      side->spatial_metric.get(i, j) = gsl::at(gsl::at(geometry.metric, i), j);
    }
  }
  const auto [det, inverse_spatial_metric] =
      determinant_and_inverse(side->spatial_metric);
  const Scalar<DataVector> sqrt_det_spatial_metric{sqrt(get(det))};
  tnsr::I<DataVector, 3, Frame::Inertial> normal_vector{num_points, 0.0};
  tnsr::i<DataVector, 3, Frame::Inertial> spatial_velocity_one_form{num_points,
                                                                    0.0};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      normal_vector.get(i) +=
          inverse_spatial_metric.get(i, j) * side->normal_covector.get(j);
      spatial_velocity_one_form.get(i) +=
          side->spatial_metric.get(i, j) * side->spatial_velocity.get(j);
    }
  }
  DataVector v_squared{num_points, 0.0};
  get(side->shift_plus_mesh_velocity_dot_normal) = 0.0;
  for (size_t i = 0; i < 3; ++i) {
    v_squared +=
        side->spatial_velocity.get(i) * spatial_velocity_one_form.get(i);
    get(side->shift_plus_mesh_velocity_dot_normal) +=
        (gsl::at(geometry.shift, i) + gsl::at(geometry.mesh_velocity, i)) *
        side->normal_covector.get(i);
  }
  const Scalar<DataVector> lorentz_factor{1.0 / sqrt(1.0 - v_squared)};
  get(side->sound_speed_squared) =
      get(equation_of_state->sound_speed_squared_from_density_and_temperature(
          side->rest_mass_density, side->temperature, side->electron_fraction));

  Scalar<DataVector> tilde_d{};
  Scalar<DataVector> tilde_ye{};
  Scalar<DataVector> tilde_tau{};
  tnsr::i<DataVector, 3, Frame::Inertial> tilde_s{};
  tnsr::I<DataVector, 3, Frame::Inertial> tilde_b{};
  Scalar<DataVector> tilde_phi{};
  grmhd::ValenciaDivClean::ConservativeFromPrimitive::apply(
      make_not_null(&tilde_d), make_not_null(&tilde_ye),
      make_not_null(&tilde_tau), make_not_null(&tilde_s),
      make_not_null(&tilde_b), make_not_null(&tilde_phi),
      side->rest_mass_density, side->electron_fraction,
      side->specific_internal_energy, side->pressure, side->spatial_velocity,
      lorentz_factor, side->magnetic_field, sqrt_det_spatial_metric,
      side->spatial_metric, side->divergence_cleaning_field);
  tnsr::I<DataVector, 3, Frame::Inertial> flux_tilde_d{};
  tnsr::I<DataVector, 3, Frame::Inertial> flux_tilde_ye{};
  tnsr::I<DataVector, 3, Frame::Inertial> flux_tilde_tau{};
  tnsr::Ij<DataVector, 3, Frame::Inertial> flux_tilde_s{};
  tnsr::IJ<DataVector, 3, Frame::Inertial> flux_tilde_b{};
  tnsr::I<DataVector, 3, Frame::Inertial> flux_tilde_phi{};
  grmhd::ValenciaDivClean::ComputeFluxes::apply(
      make_not_null(&flux_tilde_d), make_not_null(&flux_tilde_ye),
      make_not_null(&flux_tilde_tau), make_not_null(&flux_tilde_s),
      make_not_null(&flux_tilde_b), make_not_null(&flux_tilde_phi), tilde_d,
      tilde_ye, tilde_tau, tilde_s, tilde_b, tilde_phi, side->lapse,
      side->shift, sqrt_det_spatial_metric, side->spatial_metric,
      inverse_spatial_metric, side->pressure, side->spatial_velocity,
      lorentz_factor, side->magnetic_field);
  // On a moving mesh SpECTRE hands the boundary correction the fluxes
  // shifted by -v_g U.
  std::optional<tnsr::I<DataVector, 3, Frame::Inertial>> mesh_velocity{};
  std::optional<Scalar<DataVector>> normal_dot_mesh_velocity{};
  if (geometry.mesh_velocity != std::array<double, 3>{}) {
    mesh_velocity = tnsr::I<DataVector, 3, Frame::Inertial>{num_points, 0.0};
    normal_dot_mesh_velocity = Scalar<DataVector>{num_points, 0.0};
    for (size_t i = 0; i < 3; ++i) {
      const double v_g = gsl::at(geometry.mesh_velocity, i);
      mesh_velocity->get(i) = v_g;
      get(*normal_dot_mesh_velocity) += v_g * side->normal_covector.get(i);
      flux_tilde_d.get(i) -= v_g * get(tilde_d);
      flux_tilde_ye.get(i) -= v_g * get(tilde_ye);
      flux_tilde_tau.get(i) -= v_g * get(tilde_tau);
      flux_tilde_phi.get(i) -= v_g * get(tilde_phi);
      for (size_t j = 0; j < 3; ++j) {
        flux_tilde_s.get(i, j) -= v_g * tilde_s.get(j);
        flux_tilde_b.get(i, j) -= v_g * tilde_b.get(j);
      }
    }
  }
  [&side, &equation_of_state, &tilde_d, &tilde_ye, &tilde_tau, &tilde_s,
   &tilde_b, &tilde_phi, &flux_tilde_d, &flux_tilde_ye, &flux_tilde_tau,
   &flux_tilde_s, &flux_tilde_b, &flux_tilde_phi, &spatial_velocity_one_form,
   &normal_vector, &mesh_velocity, &normal_dot_mesh_velocity,
   &light_speed_density_cutoff]<typename... PackageTags>(
      tmpl::list<PackageTags...> /*meta*/) {
    Hll{1.0e-30, light_speed_density_cutoff}.dg_package_data(
        make_not_null(&get<PackageTags>(side->packaged))..., tilde_d, tilde_ye,
        tilde_tau, tilde_s, tilde_b, tilde_phi, flux_tilde_d, flux_tilde_ye,
        flux_tilde_tau, flux_tilde_s, flux_tilde_b, flux_tilde_phi, side->lapse,
        side->shift, spatial_velocity_one_form, side->spatial_metric,
        side->rest_mass_density, side->electron_fraction, side->temperature,
        side->spatial_velocity, side->normal_covector, normal_vector,
        mesh_velocity, normal_dot_mesh_velocity, *equation_of_state);
  }(Hll::dg_package_field_tags{});
}

// What the routine reads of a side.
FaceRoutine_detail::PackagedSide routine_side(const FaceSide& side) {
  const auto& packaged = side.packaged;
  return {&get<Tags::TildeD>(packaged),
          &get<Tags::TildeYe>(packaged),
          &get<Tags::TildeTau>(packaged),
          &get<Tags::TildeS<Frame::Inertial>>(packaged),
          &get<Tags::TildeB<Frame::Inertial>>(packaged),
          &get<Tags::TildePhi>(packaged),
          &get<::Tags::NormalDotFlux<Tags::TildeD>>(packaged),
          &get<::Tags::NormalDotFlux<Tags::TildeYe>>(packaged),
          &get<::Tags::NormalDotFlux<Tags::TildeTau>>(packaged),
          &get<::Tags::NormalDotFlux<Tags::TildeS<Frame::Inertial>>>(packaged),
          &get<::Tags::NormalDotFlux<Tags::TildeB<Frame::Inertial>>>(packaged),
          &get<::Tags::NormalDotFlux<Tags::TildePhi>>(packaged),
          &get<Hll::LargestOutgoingCharSpeed>(packaged),
          &get<Hll::LargestIngoingCharSpeed>(packaged),
          &get<Hll::FastOutgoingCharSpeed>(packaged),
          &get<Hll::FastIngoingCharSpeed>(packaged),
          &get<Hll::InterfaceUnitNormal>(packaged),
          &side.lapse,
          &side.shift_plus_mesh_velocity_dot_normal,
          &side.spatial_metric,
          &side.rest_mass_density,
          &side.spatial_velocity,
          &side.pressure,
          &side.specific_internal_energy,
          &side.sound_speed_squared};
}

// The corrections D, Ye, tau, S_i, B^i, Phi at the points of a face.
struct Corrections {
  Scalar<DataVector> tilde_d{num_points, 0.0};
  Scalar<DataVector> tilde_ye{num_points, 0.0};
  Scalar<DataVector> tilde_tau{num_points, 0.0};
  tnsr::i<DataVector, 3, Frame::Inertial> tilde_s{num_points, 0.0};
  tnsr::I<DataVector, 3, Frame::Inertial> tilde_b{num_points, 0.0};
  Scalar<DataVector> tilde_phi{num_points, 0.0};

  std::array<double, 10> at(const size_t pt) const {
    return {{get(tilde_d)[pt], get(tilde_ye)[pt], get(tilde_tau)[pt],
             get<0>(tilde_s)[pt], get<1>(tilde_s)[pt], get<2>(tilde_s)[pt],
             get<0>(tilde_b)[pt], get<1>(tilde_b)[pt], get<2>(tilde_b)[pt],
             get(tilde_phi)[pt]}};
  }
};

Corrections routine(const FaceRoutine_detail::Kernel& kernel,
                    const FaceSide& interior, const FaceSide& exterior,
                    const double light_speed_density_cutoff,
                    const dg::Formulation formulation) {
  Corrections result{};
  FaceRoutine_detail::boundary_terms(
      make_not_null(&result.tilde_d), make_not_null(&result.tilde_ye),
      make_not_null(&result.tilde_tau), make_not_null(&result.tilde_s),
      make_not_null(&result.tilde_b), make_not_null(&result.tilde_phi),
      routine_side(interior), routine_side(exterior), kernel,
      light_speed_density_cutoff, formulation);
  return result;
}

Corrections hll(const FaceSide& interior, const FaceSide& exterior,
                const dg::Formulation formulation) {
  Corrections result{};
  [&result, &interior, &exterior,
   &formulation]<typename... PackageTags>(tmpl::list<PackageTags...> /*meta*/) {
    Hll{1.0e-30, 1.0e-12}.dg_boundary_terms(
        make_not_null(&result.tilde_d), make_not_null(&result.tilde_ye),
        make_not_null(&result.tilde_tau), make_not_null(&result.tilde_s),
        make_not_null(&result.tilde_b), make_not_null(&result.tilde_phi),
        get<PackageTags>(interior.packaged)...,
        get<PackageTags>(exterior.packaged)..., formulation);
  }(Hll::dg_package_field_tags{});
  return result;
}

// The interior's packaged normal fluxes at a point, in the order of
// `Corrections::at`.
std::array<double, 10> normal_fluxes(const FaceSide& side, const size_t pt) {
  const auto& packaged = side.packaged;
  const auto& flux_s =
      get<::Tags::NormalDotFlux<Tags::TildeS<Frame::Inertial>>>(packaged);
  const auto& flux_b =
      get<::Tags::NormalDotFlux<Tags::TildeB<Frame::Inertial>>>(packaged);
  return {{get(get<::Tags::NormalDotFlux<Tags::TildeD>>(packaged))[pt],
           get(get<::Tags::NormalDotFlux<Tags::TildeYe>>(packaged))[pt],
           get(get<::Tags::NormalDotFlux<Tags::TildeTau>>(packaged))[pt],
           get<0>(flux_s)[pt], get<1>(flux_s)[pt], get<2>(flux_s)[pt],
           get<0>(flux_b)[pt], get<1>(flux_b)[pt], get<2>(flux_b)[pt],
           get(get<::Tags::NormalDotFlux<Tags::TildePhi>>(packaged))[pt]}};
}

void check_close(const std::array<double, 10>& a,
                 const std::array<double, 10>& b, const double tolerance,
                 const std::string& what) {
  CAPTURE(what);
  double scale = 1.0;
  for (size_t k = 0; k < a.size(); ++k) {
    scale = std::max({scale, std::abs(gsl::at(a, k)), std::abs(gsl::at(b, k))});
  }
  for (size_t k = 0; k < a.size(); ++k) {
    CAPTURE(k);
    CAPTURE(gsl::at(a, k));
    CAPTURE(gsl::at(b, k));
    CHECK(std::abs(gsl::at(a, k) - gsl::at(b, k)) <= tolerance * scale);
  }
}

// A symmetric positive definite metric, (1 + a)^T (1 + a) with a random a.
Matrix random_metric(const gsl::not_null<std::mt19937*> generator) {
  std::uniform_real_distribution<double> distribution(-0.3, 0.3);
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

// A random geometry: a constant metric, lapse and shift, a mesh velocity if
// `moving`, and a unit normal covector.
Geometry random_geometry(const gsl::not_null<std::mt19937*> generator,
                         const bool moving) {
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::uniform_real_distribution<double> symmetric(-1.0, 1.0);
  Geometry geometry{};
  geometry.lapse = 0.5 + unit(*generator);
  geometry.metric = random_metric(generator);
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(geometry.shift, i) = 0.3 * symmetric(*generator);
    gsl::at(geometry.mesh_velocity, i) =
        moving ? 0.2 * symmetric(*generator) : 0.0;
  }
  // n_i = d_i / sqrt(gamma^{ij} d_i d_j)
  tnsr::ii<DataVector, 3, Frame::Inertial> metric{1_st, 0.0};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = i; j < 3; ++j) {
      metric.get(i, j) = gsl::at(gsl::at(geometry.metric, i), j);
    }
  }
  const auto inverse = determinant_and_inverse(metric).second;
  std::array<double, 3> direction{};
  double norm_squared = 0.0;
  while (norm_squared < 0.01) {
    direction = {
        {symmetric(*generator), symmetric(*generator), symmetric(*generator)}};
    norm_squared = 0.0;
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        norm_squared += inverse.get(i, j)[0] * gsl::at(direction, i) *
                        gsl::at(direction, j);
      }
    }
  }
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(geometry.normal, i) =
        gsl::at(direction, i) / std::sqrt(norm_squared);
  }
  return geometry;
}

// Random primitive variables of the ideal gas with a speed below 0.9, without
// a magnetic field unless `magnetized`.
FaceSide random_side(const gsl::not_null<std::mt19937*> generator,
                     const Geometry& geometry, const bool magnetized) {
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::uniform_real_distribution<double> symmetric(-1.0, 1.0);
  FaceSide side{};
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
    double speed_squared = 0.0;
    for (size_t i = 0; i < 3; ++i) {
      side.spatial_velocity.get(i)[pt] = 0.4 * symmetric(*generator);
      side.magnetic_field.get(i)[pt] = magnetized ? symmetric(*generator) : 0.0;
    }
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
  return side;
}

// The exterior's normal magnetic field and divergence cleaning field set to
// the interior's, so that the cleaning pair has no jump at the face.
void match_cleaning_pair(const gsl::not_null<FaceSide*> exterior,
                         const FaceSide& interior, const Geometry& geometry) {
  // B^i += (n_j B_int^j - n_j B_ext^j) n^i, with n^i = gamma^{ij} n_j
  tnsr::ii<DataVector, 3, Frame::Inertial> metric{1_st, 0.0};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = i; j < 3; ++j) {
      metric.get(i, j) = gsl::at(gsl::at(geometry.metric, i), j);
    }
  }
  const auto inverse = determinant_and_inverse(metric).second;
  for (size_t pt = 0; pt < num_points; ++pt) {
    double jump = 0.0;
    for (size_t i = 0; i < 3; ++i) {
      jump +=
          gsl::at(geometry.normal, i) * (interior.magnetic_field.get(i)[pt] -
                                         exterior->magnetic_field.get(i)[pt]);
    }
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        exterior->magnetic_field.get(i)[pt] +=
            jump * inverse.get(i, j)[0] * gsl::at(geometry.normal, j);
      }
    }
    get(exterior->divergence_cleaning_field)[pt] =
        get(interior.divergence_cleaning_field)[pt];
  }
}

// The two sides of a face in a random geometry, completed.
struct Face {
  Geometry geometry{};
  FaceSide interior{};
  FaceSide exterior{};
};

Face random_face(const gsl::not_null<std::mt19937*> generator,
                 const bool moving, const bool magnetized,
                 const bool continuous_cleaning_pair) {
  Face face{};
  face.geometry = random_geometry(generator, moving);
  face.interior = random_side(generator, face.geometry, magnetized);
  face.exterior = random_side(generator, face.geometry, magnetized);
  if (continuous_cleaning_pair) {
    match_cleaning_pair(make_not_null(&face.exterior), face.interior,
                        face.geometry);
  }
  complete(make_not_null(&face.interior), face.geometry, 1.0);
  complete(make_not_null(&face.exterior), face.geometry, -1.0);
  return face;
}

// Where the cleaning pair has no jump and both sides share the geometry, the
// routine with an HLL kernel is Hll: the HLL flux is the same in the frame of
// the normal observer as in the coordinate frame.
void test_hll_kernel_is_hll(const gsl::not_null<std::mt19937*> generator) {
  const HllKernel kernel{};
  for (size_t trial = 0; trial < 40; ++trial) {
    CAPTURE(trial);
    const bool moving = trial % 2 == 1;
    const bool magnetized = trial % 4 < 2;
    const Face face = random_face(generator, moving, magnetized, true);
    for (const auto formulation :
         {dg::Formulation::WeakInertial, dg::Formulation::StrongInertial}) {
      const Corrections result =
          routine(kernel, face.interior, face.exterior, 0.0, formulation);
      const Corrections expected =
          hll(face.interior, face.exterior, formulation);
      for (size_t pt = 0; pt < num_points; ++pt) {
        check_close(result.at(pt), expected.at(pt), 1.0e-12, "HLL kernel");
      }
    }
  }
}

// The same state on both sides: the numerical flux is the physical flux, and
// the strong-form correction vanishes.
void test_uniform_state(const gsl::not_null<std::mt19937*> generator) {
  const HllKernel kernel{};
  for (size_t trial = 0; trial < 20; ++trial) {
    CAPTURE(trial);
    Face face{};
    face.geometry = random_geometry(generator, trial % 2 == 1);
    face.interior = random_side(generator, face.geometry, true);
    face.exterior = face.interior;
    complete(make_not_null(&face.interior), face.geometry, 1.0);
    complete(make_not_null(&face.exterior), face.geometry, -1.0);
    const Corrections weak = routine(kernel, face.interior, face.exterior, 0.0,
                                     dg::Formulation::WeakInertial);
    const Corrections strong = routine(kernel, face.interior, face.exterior,
                                       0.0, dg::Formulation::StrongInertial);
    for (size_t pt = 0; pt < num_points; ++pt) {
      check_close(weak.at(pt), normal_fluxes(face.interior, pt), 1.0e-12,
                  "weak form");
      check_close(strong.at(pt), std::array<double, 10>{}, 1.0e-12,
                  "strong form");
    }
  }
}

// Exchanging the two sides flips the sign of the correction: to the last bit
// for D, tau, S and B wherever the kernel is used, even for a kernel that is
// not symmetric in its states, and to round-off for Ye and Phi.
void test_side_swap(const gsl::not_null<std::mt19937*> generator) {
  const LeftStateKernel kernel{};
  for (size_t trial = 0; trial < 20; ++trial) {
    CAPTURE(trial);
    const Face face = random_face(generator, trial % 2 == 1, true, false);
    const Corrections forward = routine(kernel, face.interior, face.exterior,
                                        0.0, dg::Formulation::WeakInertial);
    const Corrections backward = routine(kernel, face.exterior, face.interior,
                                         0.0, dg::Formulation::WeakInertial);
    for (size_t pt = 0; pt < num_points; ++pt) {
      const auto a = forward.at(pt);
      const auto b = backward.at(pt);
      for (const size_t k : {0_st, 2_st, 3_st, 4_st, 5_st, 6_st, 7_st, 8_st}) {
        CAPTURE(k);
        CHECK(gsl::at(a, k) == -gsl::at(b, k));
      }
      CHECK(gsl::at(a, 1) == approx(-gsl::at(b, 1)));
      CHECK(gsl::at(a, 9) == approx(-gsl::at(b, 9)));
    }
  }
}

// Hll's correction `correction` in the weak form at the point `pt` of `face`,
// with the whole magnetic field between the light-speed bounds.
std::array<double, 10> with_light_speed_field(std::array<double, 10> correction,
                                              const Face& face,
                                              const size_t pt) {
  using FieldTag = Tags::TildeB<Frame::Inertial>;
  using FluxTag = ::Tags::NormalDotFlux<FieldTag>;
  const auto& interior = face.interior.packaged;
  const auto& exterior = face.exterior.packaged;
  const double lambda_max =
      std::max({0.0, get(get<Hll::LargestOutgoingCharSpeed>(interior))[pt],
                -get(get<Hll::LargestIngoingCharSpeed>(exterior))[pt]});
  const double lambda_min =
      std::min({0.0, get(get<Hll::LargestIngoingCharSpeed>(interior))[pt],
                -get(get<Hll::LargestOutgoingCharSpeed>(exterior))[pt]});
  for (size_t i = 0; i < 3; ++i) {
    const double u_int = get<FieldTag>(interior).get(i)[pt];
    const double u_ext = get<FieldTag>(exterior).get(i)[pt];
    const double f_int = get<FluxTag>(interior).get(i)[pt];
    const double f_ext = get<FluxTag>(exterior).get(i)[pt];
    gsl::at(correction, 6 + i) = (lambda_max * f_int + lambda_min * f_ext +
                                  lambda_max * lambda_min * (u_ext - u_int)) /
                                 (lambda_max - lambda_min);
  }
  return correction;
}

// The points that keep the HLL flux: where the kernel's flux is not finite,
// at or below the density cutoff, and where the frame cannot be built. The
// whole magnetic field takes the light-speed bounds where the frame cannot be
// built, and at or below the cutoff where the face's two pairs of bounds
// agree.
void test_fallbacks(const gsl::not_null<std::mt19937*> generator) {
  for (size_t trial = 0; trial < 20; ++trial) {
    CAPTURE(trial);
    const Face face = random_face(generator, trial % 2 == 1, true, true);
    for (const auto formulation :
         {dg::Formulation::WeakInertial, dg::Formulation::StrongInertial}) {
      const Corrections expected =
          hll(face.interior, face.exterior, formulation);
      const Corrections not_finite = routine(NotFiniteKernel{}, face.interior,
                                             face.exterior, 0.0, formulation);
      const Corrections below_cutoff =
          routine(HllKernel{}, face.interior, face.exterior, 10.0, formulation);
      for (size_t pt = 0; pt < num_points; ++pt) {
        check_close(not_finite.at(pt), expected.at(pt), 1.0e-12, "not finite");
        check_close(below_cutoff.at(pt), expected.at(pt), 1.0e-12,
                    "below the cutoff");
      }
    }
    // Both sides packaged at or below the cutoff: each side's two pairs of
    // bounds are its light speeds, so the face's two pairs agree and the
    // frame is not built.
    Face packaged_below = face;
    complete(make_not_null(&packaged_below.interior), packaged_below.geometry,
             1.0, 10.0);
    complete(make_not_null(&packaged_below.exterior), packaged_below.geometry,
             -1.0, 10.0);
    const Corrections both_below =
        routine(HllKernel{}, packaged_below.interior, packaged_below.exterior,
                10.0, dg::Formulation::WeakInertial);
    const Corrections both_below_hll =
        hll(packaged_below.interior, packaged_below.exterior,
            dg::Formulation::WeakInertial);
    for (size_t pt = 0; pt < num_points; ++pt) {
      check_close(
          both_below.at(pt),
          with_light_speed_field(both_below_hll.at(pt), packaged_below, pt),
          1.0e-12, "both sides below the cutoff");
    }
    // A face whose averaged lapse is zero has no frame.
    Face no_frame = face;
    get(no_frame.interior.lapse) = 0.0;
    get(no_frame.exterior.lapse) = 0.0;
    const Corrections result =
        routine(HllKernel{}, no_frame.interior, no_frame.exterior, 0.0,
                dg::Formulation::WeakInertial);
    const Corrections expected =
        hll(face.interior, face.exterior, dg::Formulation::WeakInertial);
    for (size_t pt = 0; pt < num_points; ++pt) {
      check_close(result.at(pt),
                  with_light_speed_field(expected.at(pt), face, pt), 1.0e-12,
                  "no frame");
    }
  }
}
}  // namespace

SPECTRE_TEST_CASE("Unit.GrMhd.ValenciaDivClean.BoundaryCorrections.FaceRoutine",
                  "[Unit][GrMhd]") {
  MAKE_GENERATOR(generator);
  test_hll_kernel_is_hll(make_not_null(&generator));
  test_uniform_state(make_not_null(&generator));
  test_side_swap(make_not_null(&generator));
  test_fallbacks(make_not_null(&generator));
}
