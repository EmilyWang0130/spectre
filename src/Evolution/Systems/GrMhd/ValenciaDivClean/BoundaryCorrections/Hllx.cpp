// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/Hllx.hpp"

#include <memory>
#include <optional>
#include <pup.h>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/FaceRoutine.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/Hlld.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/HllxKernel.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/SpecialRelativisticMhd.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "Utilities/Gsl.hpp"

namespace grmhd::ValenciaDivClean::BoundaryCorrections {
namespace {
// The kernel of Hllx at a point of a face.
class PointKernel final : public FaceRoutine_detail::Kernel {
 public:
  void solve(
      const gsl::not_null<SpecialRelativisticMhd_detail::StateVector*> flux,
      const SpecialRelativisticMhd_detail::PrimitiveState& left,
      const SpecialRelativisticMhd_detail::PrimitiveState& right,
      const double normal_magnetic_field, const double adiabatic_index,
      const double ray_speed) const override {
    HllxKernel_detail::hllx_flux(flux, left, right, normal_magnetic_field,
                                 adiabatic_index, ray_speed);
  }
};
}  // namespace

Hllx::Hllx(const double magnetic_field_magnitude_for_hydro,
           const double light_speed_density_cutoff)
    : magnetic_field_magnitude_for_hydro_(magnetic_field_magnitude_for_hydro),
      light_speed_density_cutoff_(light_speed_density_cutoff) {}

Hllx::Hllx(CkMigrateMessage* /*unused*/) {}

std::unique_ptr<evolution::BoundaryCorrection> Hllx::get_clone() const {
  return std::make_unique<Hllx>(*this);
}

void Hllx::pup(PUP::er& p) {
  BoundaryCorrection::pup(p);
  p | magnetic_field_magnitude_for_hydro_;
  p | light_speed_density_cutoff_;
}

// The packaged data is exactly Hlld's.
double Hllx::dg_package_data(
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
    const tnsr::I<DataVector, 3, Frame::Inertial>& normal_vector,
    const std::optional<tnsr::I<DataVector, 3, Frame::Inertial>>& mesh_velocity,
    const std::optional<Scalar<DataVector>>& normal_dot_mesh_velocity,
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state) const {
  return Hlld{magnetic_field_magnitude_for_hydro_, light_speed_density_cutoff_}
      .dg_package_data(
          packaged_tilde_d, packaged_tilde_ye, packaged_tilde_tau,
          packaged_tilde_s, packaged_tilde_b, packaged_tilde_phi,
          packaged_normal_dot_flux_tilde_d, packaged_normal_dot_flux_tilde_ye,
          packaged_normal_dot_flux_tilde_tau, packaged_normal_dot_flux_tilde_s,
          packaged_normal_dot_flux_tilde_b, packaged_normal_dot_flux_tilde_phi,
          packaged_largest_outgoing_char_speed,
          packaged_largest_ingoing_char_speed,
          packaged_fast_outgoing_char_speed, packaged_fast_ingoing_char_speed,
          packaged_interface_unit_normal, packaged_interface_lapse,
          packaged_interface_shift_plus_mesh_velocity_dot_normal,
          packaged_interface_spatial_metric, packaged_rest_mass_density,
          packaged_spatial_velocity, packaged_pressure,
          packaged_specific_internal_energy, packaged_sound_speed_squared,
          tilde_d, tilde_ye, tilde_tau, tilde_s, tilde_b, tilde_phi,
          flux_tilde_d, flux_tilde_ye, flux_tilde_tau, flux_tilde_s,
          flux_tilde_b, flux_tilde_phi, lapse, shift, spatial_velocity_one_form,
          spatial_metric, rest_mass_density, electron_fraction, temperature,
          spatial_velocity, normal_covector, normal_vector, mesh_velocity,
          normal_dot_mesh_velocity, equation_of_state);
}

void Hllx::dg_boundary_terms(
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
  // The routine of FaceRoutine.hpp with the kernel of HLLx.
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

bool operator==(const Hllx& lhs, const Hllx& rhs) {
  return lhs.magnetic_field_magnitude_for_hydro_ ==
             rhs.magnetic_field_magnitude_for_hydro_ and
         lhs.light_speed_density_cutoff_ == rhs.light_speed_density_cutoff_;
}

bool operator!=(const Hllx& lhs, const Hllx& rhs) { return not(lhs == rhs); }

// NOLINTNEXTLINE
PUP::able::PUP_ID Hllx::my_PUP_ID = 0;
}  // namespace grmhd::ValenciaDivClean::BoundaryCorrections
