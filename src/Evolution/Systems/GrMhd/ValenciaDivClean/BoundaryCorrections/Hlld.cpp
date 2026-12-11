// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/Hlld.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <pup.h>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tags/TempTensor.hpp"
#include "DataStructures/Tensor/EagerMath/Determinant.hpp"
#include "DataStructures/Tensor/EagerMath/DotProduct.hpp"
#include "DataStructures/Tensor/EagerMath/Magnitude.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/FaceRoutine.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/HlldKernel.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/SpecialRelativisticMhd.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/NormalDotFlux.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/TMPL.hpp"

namespace grmhd::ValenciaDivClean::BoundaryCorrections {
namespace {
// The kernel of Hlld at a point of a face.
class PointKernel final : public FaceRoutine_detail::Kernel {
 public:
  void solve(
      const gsl::not_null<SpecialRelativisticMhd_detail::StateVector*> flux,
      const SpecialRelativisticMhd_detail::PrimitiveState& left,
      const SpecialRelativisticMhd_detail::PrimitiveState& right,
      const double normal_magnetic_field, const double adiabatic_index,
      const double ray_speed) const override {
    HlldKernel_detail::hlld_flux(flux, left, right, normal_magnetic_field,
                                 adiabatic_index, ray_speed);
  }
};
}  // namespace

Hlld::Hlld(const double magnetic_field_magnitude_for_hydro,
           const double light_speed_density_cutoff)
    : magnetic_field_magnitude_for_hydro_(magnetic_field_magnitude_for_hydro),
      light_speed_density_cutoff_(light_speed_density_cutoff) {}

Hlld::Hlld(CkMigrateMessage* /*unused*/) {}

std::unique_ptr<evolution::BoundaryCorrection> Hlld::get_clone() const {
  return std::make_unique<Hlld>(*this);
}

void Hlld::pup(PUP::er& p) {
  BoundaryCorrection::pup(p);
  p | magnetic_field_magnitude_for_hydro_;
  p | light_speed_density_cutoff_;
}

double Hlld::dg_package_data(
    const gsl::not_null<Scalar<DataVector>*> packaged_tilde_d,
    const gsl::not_null<Scalar<DataVector>*> packaged_tilde_ye,
    const gsl::not_null<Scalar<DataVector>*> packaged_tilde_tau,
    const gsl::not_null<tnsr::i<DataVector, 3, Frame::Inertial>*>
        packaged_tilde_s,
    const gsl::not_null<tnsr::I<DataVector, 3, Frame::Inertial>*>
        packaged_tilde_b,
    const gsl::not_null<Scalar<DataVector>*> packaged_tilde_phi,
    const gsl::not_null<Scalar<DataVector>*> packaged_normal_dot_flux_tilde_d,
    const gsl::not_null<Scalar<DataVector>*> packaged_normal_dot_flux_tilde_ye,
    const gsl::not_null<Scalar<DataVector>*> packaged_normal_dot_flux_tilde_tau,
    const gsl::not_null<tnsr::i<DataVector, 3, Frame::Inertial>*>
        packaged_normal_dot_flux_tilde_s,
    const gsl::not_null<tnsr::I<DataVector, 3, Frame::Inertial>*>
        packaged_normal_dot_flux_tilde_b,
    const gsl::not_null<Scalar<DataVector>*> packaged_normal_dot_flux_tilde_phi,
    const gsl::not_null<Scalar<DataVector>*>
        packaged_largest_outgoing_char_speed,
    const gsl::not_null<Scalar<DataVector>*>
        packaged_largest_ingoing_char_speed,
    const gsl::not_null<Scalar<DataVector>*> packaged_fast_outgoing_char_speed,
    const gsl::not_null<Scalar<DataVector>*> packaged_fast_ingoing_char_speed,
    const gsl::not_null<tnsr::i<DataVector, 3, Frame::Inertial>*>
        packaged_interface_unit_normal,
    const gsl::not_null<Scalar<DataVector>*> packaged_interface_lapse,
    const gsl::not_null<Scalar<DataVector>*>
        packaged_interface_shift_plus_mesh_velocity_dot_normal,
    const gsl::not_null<tnsr::ii<DataVector, 3, Frame::Inertial>*>
        packaged_interface_spatial_metric,
    const gsl::not_null<Scalar<DataVector>*> packaged_rest_mass_density,
    const gsl::not_null<tnsr::I<DataVector, 3, Frame::Inertial>*>
        packaged_spatial_velocity,
    const gsl::not_null<Scalar<DataVector>*> packaged_pressure,
    const gsl::not_null<Scalar<DataVector>*> packaged_specific_internal_energy,
    const gsl::not_null<Scalar<DataVector>*> packaged_sound_speed_squared,

    const Scalar<DataVector>& tilde_d, const Scalar<DataVector>& tilde_ye,
    const Scalar<DataVector>& tilde_tau,
    const tnsr::i<DataVector, 3, Frame::Inertial>& tilde_s,
    const tnsr::I<DataVector, 3, Frame::Inertial>& tilde_b,
    const Scalar<DataVector>& tilde_phi,

    const tnsr::I<DataVector, 3, Frame::Inertial>& flux_tilde_d,
    const tnsr::I<DataVector, 3, Frame::Inertial>& flux_tilde_ye,
    const tnsr::I<DataVector, 3, Frame::Inertial>& flux_tilde_tau,
    const tnsr::Ij<DataVector, 3, Frame::Inertial>& flux_tilde_s,
    const tnsr::IJ<DataVector, 3, Frame::Inertial>& flux_tilde_b,
    const tnsr::I<DataVector, 3, Frame::Inertial>& flux_tilde_phi,

    const Scalar<DataVector>& lapse,
    const tnsr::I<DataVector, 3, Frame::Inertial>& shift,
    const tnsr::i<DataVector, 3, Frame::Inertial>& spatial_velocity_one_form,
    const tnsr::ii<DataVector, 3, Frame::Inertial>& spatial_metric,

    const Scalar<DataVector>& rest_mass_density,
    const Scalar<DataVector>& electron_fraction,
    const Scalar<DataVector>& temperature,
    const tnsr::I<DataVector, 3, Frame::Inertial>& spatial_velocity,

    const tnsr::i<DataVector, 3, Frame::Inertial>& normal_covector,
    const tnsr::I<DataVector, 3, Frame::Inertial>& /*normal_vector*/,
    const std::optional<tnsr::I<DataVector, 3, Frame::Inertial>>&
    /*mesh_velocity*/,
    const std::optional<Scalar<DataVector>>& normal_dot_mesh_velocity,
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state) const {
  const size_t num_points = get(rest_mass_density).size();
  get(*packaged_sound_speed_squared) = clamp(
      get(equation_of_state.sound_speed_squared_from_density_and_temperature(
          rest_mass_density, temperature, electron_fraction)),
      0.0, 1.0);
  const bool has_b_field =
      max(get(magnitude(tilde_b))) > magnetic_field_magnitude_for_hydro_;
  {
    // The bounds of the divergence cleaning pair: the speed of light, or,
    // on a face without a magnetic field, the hydrodynamic speeds.
    Scalar<DataVector> shift_dot_normal = tilde_d;
    dot_product(make_not_null(&shift_dot_normal), shift, normal_covector);
    get(*packaged_largest_outgoing_char_speed) =
        get(lapse) - get(shift_dot_normal);
    get(*packaged_largest_ingoing_char_speed) =
        -get(lapse) - get(shift_dot_normal);
    if (not has_b_field and
        (max(get(rest_mass_density)) > light_speed_density_cutoff_)) {
      Variables<tmpl::list<::Tags::TempScalar<0>, ::Tags::TempScalar<1>,
                           ::Tags::TempScalar<2>, ::Tags::TempScalar<3>>>
          temp_buffer{num_points};
      auto& v_dot_normal = get<::Tags::TempScalar<0>>(temp_buffer);
      auto& v_squared = get<::Tags::TempScalar<1>>(temp_buffer);
      auto& discriminant = get(get<::Tags::TempScalar<2>>(temp_buffer));
      auto& one_minus_v2_cs2 = get(get<::Tags::TempScalar<3>>(temp_buffer));
      const DataVector& sound_speed_squared =
          get(*packaged_sound_speed_squared);
      dot_product(make_not_null(&v_dot_normal), spatial_velocity,
                  normal_covector);
      dot_product(make_not_null(&v_squared), spatial_velocity,
                  spatial_velocity_one_form);
      get(v_squared) = clamp(get(v_squared), 0.0, 1.0 - 1.0e-8);
      one_minus_v2_cs2 = 1.0 - get(v_squared) * sound_speed_squared;
      discriminant = sound_speed_squared * (1.0 - get(v_squared)) *
                     (one_minus_v2_cs2 -
                      square(get(v_dot_normal)) * (1.0 - sound_speed_squared));
      discriminant = max(discriminant, 0.0);
      discriminant = sqrt(discriminant);
      for (size_t i = 0; i < num_points; ++i) {
        if (get(rest_mass_density)[i] > light_speed_density_cutoff_) {
          const double center =
              get(v_dot_normal)[i] * (1.0 - sound_speed_squared[i]);
          get(*packaged_largest_outgoing_char_speed)[i] =
              get(lapse)[i] / one_minus_v2_cs2[i] * (center + discriminant[i]) -
              get(shift_dot_normal)[i];
          get(*packaged_largest_ingoing_char_speed)[i] =
              get(lapse)[i] / one_minus_v2_cs2[i] * (center - discriminant[i]) -
              get(shift_dot_normal)[i];
        }
      }
    }
    if (normal_dot_mesh_velocity.has_value()) {
      get(*packaged_largest_outgoing_char_speed) -=
          get(*normal_dot_mesh_velocity);
      get(*packaged_largest_ingoing_char_speed) -=
          get(*normal_dot_mesh_velocity);
    }
  }

  *packaged_tilde_d = tilde_d;
  *packaged_tilde_ye = tilde_ye;
  *packaged_tilde_tau = tilde_tau;
  *packaged_tilde_s = tilde_s;
  *packaged_tilde_b = tilde_b;
  *packaged_tilde_phi = tilde_phi;
  *packaged_interface_unit_normal = normal_covector;
  // The geometry of this side, from which dg_boundary_terms builds the frame
  // of the face with the other side's. The face moves through the frame of
  // the normal observer at (beta^i n_i + n_i v_g^i) / alpha: the fluxes that
  // reach this function are already shifted by -v_g U.
  *packaged_interface_lapse = lapse;
  dot_product(packaged_interface_shift_plus_mesh_velocity_dot_normal, shift,
              normal_covector);
  if (normal_dot_mesh_velocity.has_value()) {
    get(*packaged_interface_shift_plus_mesh_velocity_dot_normal) +=
        get(*normal_dot_mesh_velocity);
  }
  *packaged_interface_spatial_metric = spatial_metric;
  *packaged_rest_mass_density = rest_mass_density;
  *packaged_spatial_velocity = spatial_velocity;
  // The pressure and the specific internal energy from the temperature, as
  // the equation of state gives them (from the energy, a tabulated equation of
  // state would root-find the temperature).
  *packaged_pressure = equation_of_state.pressure_from_density_and_temperature(
      rest_mass_density, temperature, electron_fraction);
  *packaged_specific_internal_energy =
      equation_of_state.specific_internal_energy_from_density_and_temperature(
          rest_mass_density, temperature, electron_fraction);

  // The fast-magnetosonic speeds of this side with its own lapse, shift and
  // spatial metric, as in Hll: the estimate a^2 = c_s^2 + v_A^2 (1 - c_s^2),
  // which drops the direction of the field and bounds the fast speed, put
  // through the dispersion relation of the sound speeds. They bound the HLL
  // flux of all variables but the divergence cleaning pair. Without a
  // magnetic field, and in the atmosphere, they are the bounds of the pair.
  *packaged_fast_outgoing_char_speed = *packaged_largest_outgoing_char_speed;
  *packaged_fast_ingoing_char_speed = *packaged_largest_ingoing_char_speed;
  if (has_b_field) {
    Variables<tmpl::list<::Tags::TempScalar<0>, ::Tags::TempScalar<1>,
                         ::Tags::TempScalar<2>, ::Tags::TempScalar<3>,
                         ::Tags::TempScalar<4>, ::Tags::TempScalar<5>,
                         ::Tags::TempScalar<6>, ::Tags::TempScalar<7>>>
        temp_buffer{num_points};
    auto& v_dot_normal = get<::Tags::TempScalar<0>>(temp_buffer);
    auto& v_squared = get<::Tags::TempScalar<1>>(temp_buffer);
    auto& b_squared = get<::Tags::TempScalar<2>>(temp_buffer);
    auto& b_dot_v = get<::Tags::TempScalar<3>>(temp_buffer);
    auto& a_squared = get(get<::Tags::TempScalar<4>>(temp_buffer));
    auto& one_minus_v2_a2 = get(get<::Tags::TempScalar<5>>(temp_buffer));
    auto& rho_h = get(get<::Tags::TempScalar<6>>(temp_buffer));
    auto& one_minus_a_squared = get(get<::Tags::TempScalar<7>>(temp_buffer));
    const DataVector& sound_speed_squared = get(*packaged_sound_speed_squared);
    dot_product(make_not_null(&v_dot_normal), spatial_velocity,
                normal_covector);
    dot_product(make_not_null(&v_squared), spatial_velocity,
                spatial_velocity_one_form);
    get(v_squared) = clamp(get(v_squared), 0.0, 1.0 - 1.0e-8);
    dot_product(make_not_null(&b_squared), tilde_b, tilde_b, spatial_metric);
    dot_product(make_not_null(&b_dot_v), tilde_b, spatial_velocity_one_form);
    // b^2 = B^2 / W^2 + (B^i v_i)^2 with B^i = tilde_B^i / sqrt(gamma), and
    // v_A^2 = b^2 / (b^2 + rho h)
    get(b_squared) =
        (get(b_squared) * (1.0 - get(v_squared)) + square(get(b_dot_v))) /
        get(determinant(spatial_metric));
    rho_h = get(rest_mass_density) *
                (1.0 + get(*packaged_specific_internal_energy)) +
            get(*packaged_pressure);
    a_squared = get(b_squared) / (get(b_squared) + rho_h);
    a_squared = clamp(a_squared, 0.0, 1.0);
    // Where the field dominates, v_A^2 and a^2 are close to one, and 1 - a^2,
    // 1 - v^2 a^2 and the bracket of the discriminant would lose digits if
    // taken by subtraction. So they are built from
    // 1 - v_A^2 = rho h / (b^2 + rho h), clamped as v_A^2 is.
    one_minus_a_squared = rho_h / (get(b_squared) + rho_h);
    one_minus_a_squared = clamp(one_minus_a_squared, 0.0, 1.0);
    a_squared = sound_speed_squared + a_squared * (1.0 - sound_speed_squared);
    one_minus_a_squared *= 1.0 - sound_speed_squared;
    // The dispersion relation with a^2 for c_s^2, with
    // 1 - v^2 a^2 = (1 - v^2) + v^2 (1 - a^2) and the bracket
    // 1 - v^2 a^2 - v_n^2 (1 - a^2) = (1 - v^2) + (v^2 - v_n^2) (1 - a^2)
    one_minus_v2_a2 =
        (1.0 - get(v_squared)) + get(v_squared) * one_minus_a_squared;
    auto& discriminant = get(b_dot_v);
    discriminant =
        a_squared * (1.0 - get(v_squared)) *
        ((1.0 - get(v_squared)) +
         (get(v_squared) - square(get(v_dot_normal))) * one_minus_a_squared);
    discriminant = max(discriminant, 0.0);
    discriminant = sqrt(discriminant);
    get(v_dot_normal) *= one_minus_a_squared;
    // The coordinate speeds subtract beta^i n_i and the mesh velocity's
    // normal component.
    get(*packaged_fast_outgoing_char_speed) =
        get(lapse) * (get(v_dot_normal) + discriminant) / one_minus_v2_a2 -
        get(*packaged_interface_shift_plus_mesh_velocity_dot_normal);
    get(*packaged_fast_ingoing_char_speed) =
        get(lapse) * (get(v_dot_normal) - discriminant) / one_minus_v2_a2 -
        get(*packaged_interface_shift_plus_mesh_velocity_dot_normal);
    for (size_t i = 0; i < num_points; ++i) {
      if (get(rest_mass_density)[i] <= light_speed_density_cutoff_) {
        get(*packaged_fast_outgoing_char_speed)[i] =
            get(*packaged_largest_outgoing_char_speed)[i];
        get(*packaged_fast_ingoing_char_speed)[i] =
            get(*packaged_largest_ingoing_char_speed)[i];
      }
    }
  }

  normal_dot_flux(packaged_normal_dot_flux_tilde_d, normal_covector,
                  flux_tilde_d);
  normal_dot_flux(packaged_normal_dot_flux_tilde_ye, normal_covector,
                  flux_tilde_ye);
  normal_dot_flux(packaged_normal_dot_flux_tilde_tau, normal_covector,
                  flux_tilde_tau);
  normal_dot_flux(packaged_normal_dot_flux_tilde_s, normal_covector,
                  flux_tilde_s);
  normal_dot_flux(packaged_normal_dot_flux_tilde_b, normal_covector,
                  flux_tilde_b);
  normal_dot_flux(packaged_normal_dot_flux_tilde_phi, normal_covector,
                  flux_tilde_phi);

  using std::max;
  return max(max(abs(get(*packaged_largest_outgoing_char_speed))),
             max(abs(get(*packaged_largest_ingoing_char_speed))));
}

void Hlld::dg_boundary_terms(
    const gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_d,
    const gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_ye,
    const gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_tau,
    const gsl::not_null<tnsr::i<DataVector, 3, Frame::Inertial>*>
        boundary_correction_tilde_s,
    const gsl::not_null<tnsr::I<DataVector, 3, Frame::Inertial>*>
        boundary_correction_tilde_b,
    const gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_phi,
    const Scalar<DataVector>& tilde_d_int,
    const Scalar<DataVector>& tilde_ye_int,
    const Scalar<DataVector>& tilde_tau_int,
    const tnsr::i<DataVector, 3, Frame::Inertial>& tilde_s_int,
    const tnsr::I<DataVector, 3, Frame::Inertial>& tilde_b_int,
    const Scalar<DataVector>& tilde_phi_int,
    const Scalar<DataVector>& normal_dot_flux_tilde_d_int,
    const Scalar<DataVector>& normal_dot_flux_tilde_ye_int,
    const Scalar<DataVector>& normal_dot_flux_tilde_tau_int,
    const tnsr::i<DataVector, 3, Frame::Inertial>& normal_dot_flux_tilde_s_int,
    const tnsr::I<DataVector, 3, Frame::Inertial>& normal_dot_flux_tilde_b_int,
    const Scalar<DataVector>& normal_dot_flux_tilde_phi_int,
    const Scalar<DataVector>& largest_outgoing_char_speed_int,
    const Scalar<DataVector>& largest_ingoing_char_speed_int,
    const Scalar<DataVector>& fast_outgoing_char_speed_int,
    const Scalar<DataVector>& fast_ingoing_char_speed_int,
    const tnsr::i<DataVector, 3, Frame::Inertial>& interface_unit_normal_int,
    const Scalar<DataVector>& interface_lapse_int,
    const Scalar<DataVector>& interface_shift_plus_mesh_velocity_dot_normal_int,
    const tnsr::ii<DataVector, 3, Frame::Inertial>&
        interface_spatial_metric_int,
    const Scalar<DataVector>& rest_mass_density_int,
    const tnsr::I<DataVector, 3, Frame::Inertial>& spatial_velocity_int,
    const Scalar<DataVector>& pressure_int,
    const Scalar<DataVector>& specific_internal_energy_int,
    const Scalar<DataVector>& sound_speed_squared_int,
    const Scalar<DataVector>& tilde_d_ext,
    const Scalar<DataVector>& tilde_ye_ext,
    const Scalar<DataVector>& tilde_tau_ext,
    const tnsr::i<DataVector, 3, Frame::Inertial>& tilde_s_ext,
    const tnsr::I<DataVector, 3, Frame::Inertial>& tilde_b_ext,
    const Scalar<DataVector>& tilde_phi_ext,
    const Scalar<DataVector>& normal_dot_flux_tilde_d_ext,
    const Scalar<DataVector>& normal_dot_flux_tilde_ye_ext,
    const Scalar<DataVector>& normal_dot_flux_tilde_tau_ext,
    const tnsr::i<DataVector, 3, Frame::Inertial>& normal_dot_flux_tilde_s_ext,
    const tnsr::I<DataVector, 3, Frame::Inertial>& normal_dot_flux_tilde_b_ext,
    const Scalar<DataVector>& normal_dot_flux_tilde_phi_ext,
    const Scalar<DataVector>& largest_outgoing_char_speed_ext,
    const Scalar<DataVector>& largest_ingoing_char_speed_ext,
    const Scalar<DataVector>& fast_outgoing_char_speed_ext,
    const Scalar<DataVector>& fast_ingoing_char_speed_ext,
    const tnsr::i<DataVector, 3, Frame::Inertial>& interface_unit_normal_ext,
    const Scalar<DataVector>& interface_lapse_ext,
    const Scalar<DataVector>& interface_shift_plus_mesh_velocity_dot_normal_ext,
    const tnsr::ii<DataVector, 3, Frame::Inertial>&
        interface_spatial_metric_ext,
    const Scalar<DataVector>& rest_mass_density_ext,
    const tnsr::I<DataVector, 3, Frame::Inertial>& spatial_velocity_ext,
    const Scalar<DataVector>& pressure_ext,
    const Scalar<DataVector>& specific_internal_energy_ext,
    const Scalar<DataVector>& sound_speed_squared_ext,
    const dg::Formulation dg_formulation) const {
  // The routine of FaceRoutine.hpp with the kernel of HLLD.
  const FaceRoutine_detail::PackagedSide interior{
      &tilde_d_int,
      &tilde_ye_int,
      &tilde_tau_int,
      &tilde_s_int,
      &tilde_b_int,
      &tilde_phi_int,
      &normal_dot_flux_tilde_d_int,
      &normal_dot_flux_tilde_ye_int,
      &normal_dot_flux_tilde_tau_int,
      &normal_dot_flux_tilde_s_int,
      &normal_dot_flux_tilde_b_int,
      &normal_dot_flux_tilde_phi_int,
      &largest_outgoing_char_speed_int,
      &largest_ingoing_char_speed_int,
      &fast_outgoing_char_speed_int,
      &fast_ingoing_char_speed_int,
      &interface_unit_normal_int,
      &interface_lapse_int,
      &interface_shift_plus_mesh_velocity_dot_normal_int,
      &interface_spatial_metric_int,
      &rest_mass_density_int,
      &spatial_velocity_int,
      &pressure_int,
      &specific_internal_energy_int,
      &sound_speed_squared_int};
  const FaceRoutine_detail::PackagedSide exterior{
      &tilde_d_ext,
      &tilde_ye_ext,
      &tilde_tau_ext,
      &tilde_s_ext,
      &tilde_b_ext,
      &tilde_phi_ext,
      &normal_dot_flux_tilde_d_ext,
      &normal_dot_flux_tilde_ye_ext,
      &normal_dot_flux_tilde_tau_ext,
      &normal_dot_flux_tilde_s_ext,
      &normal_dot_flux_tilde_b_ext,
      &normal_dot_flux_tilde_phi_ext,
      &largest_outgoing_char_speed_ext,
      &largest_ingoing_char_speed_ext,
      &fast_outgoing_char_speed_ext,
      &fast_ingoing_char_speed_ext,
      &interface_unit_normal_ext,
      &interface_lapse_ext,
      &interface_shift_plus_mesh_velocity_dot_normal_ext,
      &interface_spatial_metric_ext,
      &rest_mass_density_ext,
      &spatial_velocity_ext,
      &pressure_ext,
      &specific_internal_energy_ext,
      &sound_speed_squared_ext};
  FaceRoutine_detail::boundary_terms(
      boundary_correction_tilde_d, boundary_correction_tilde_ye,
      boundary_correction_tilde_tau, boundary_correction_tilde_s,
      boundary_correction_tilde_b, boundary_correction_tilde_phi, interior,
      exterior, PointKernel{}, light_speed_density_cutoff_, dg_formulation);
}

bool operator==(const Hlld& lhs, const Hlld& rhs) {
  return lhs.magnetic_field_magnitude_for_hydro_ ==
             rhs.magnetic_field_magnitude_for_hydro_ and
         lhs.light_speed_density_cutoff_ == rhs.light_speed_density_cutoff_;
}

bool operator!=(const Hlld& lhs, const Hlld& rhs) { return not(lhs == rhs); }

// NOLINTNEXTLINE
PUP::able::PUP_ID Hlld::my_PUP_ID = 0;
}  // namespace grmhd::ValenciaDivClean::BoundaryCorrections
