// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <limits>
#include <memory>
#include <optional>

#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Evolution/BoundaryCorrection.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/Hlld.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "Options/String.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/EquationOfState.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Serialization/CharmPupable.hpp"
#include "Utilities/TMPL.hpp"

/// \cond
class DataVector;
namespace PUP {
class er;
}  // namespace PUP
/// \endcond

namespace grmhd::ValenciaDivClean::BoundaryCorrections {
/*!
 * \brief An HLLx Riemann solver
 *
 * The seven-wave solver HLLx: the HLLD solver of \cite Mignone2009 with the
 * two slow magnetosonic fronts restored, the construction that
 * \cite Zhang2026 give for Newtonian MHD, written in the relativistic
 * variables. Its fan has a fast, a rotational and a slow front
 * on each side and the contact between them. Where the field is along the
 * normal, the fast and the rotational waves coincide and the flux is a closed
 * form between the slow (acoustic) speeds. The fan, its iteration and the
 * field-aligned branch are documented with the functions that compute them,
 * `grmhd::ValenciaDivClean::BoundaryCorrections::HllxKernel_detail`; the
 * HLLD fan they
 * start from is that of `Hlld`.
 *
 * Everything around the solver at a point is `Hlld`'s: the packaged data,
 * the frame of the face and the boundary correction \f$G\f$ built from the
 * flux on its ray, the divergence cleaning pair, the flux of
 * \f$\tilde{D} Y_e\f$, the canonical orientation, the HLL flux where the
 * solver cannot be used. See `Hlld` for all of these. A point keeps the flux of
 * the HLLD fan where the seven-wave fan is not found, and the HLL flux where
 * the HLLD fan is not found either, except at points that pass the
 * field-aligned branch's fallback tests and its check of the contact speed,
 * which take that branch.
 *
 * The closure of the seven-wave fan is an ideal gas whose adiabatic index is
 * the mean of the two sides' \f$1 + p / (\rho \epsilon)\f$, the index of the
 * first guess of `Hlld`'s iteration. The sound speeds are those of the
 * equation of state of the evolution.
 *
 * \note
 * - In the strong form the `dg_boundary_terms` function returns
 *   \f$G - F_\text{int}\f$.
 */
class Hllx final : public evolution::BoundaryCorrection {
 public:
  /// @{
  /// The packaged data and the options are `Hlld`'s.
  using LargestOutgoingCharSpeed = Hlld::LargestOutgoingCharSpeed;
  using LargestIngoingCharSpeed = Hlld::LargestIngoingCharSpeed;
  using FastOutgoingCharSpeed = Hlld::FastOutgoingCharSpeed;
  using FastIngoingCharSpeed = Hlld::FastIngoingCharSpeed;
  using InterfaceUnitNormal = Hlld::InterfaceUnitNormal;
  using InterfaceLapse = Hlld::InterfaceLapse;
  using InterfaceShiftPlusMeshVelocityDotNormal =
      Hlld::InterfaceShiftPlusMeshVelocityDotNormal;
  using InterfaceSpatialMetric = Hlld::InterfaceSpatialMetric;

  using MagneticFieldMagnitudeForHydro = Hlld::MagneticFieldMagnitudeForHydro;
  using LightSpeedDensityCutoff = Hlld::LightSpeedDensityCutoff;
  /// @}
  using options =
      tmpl::list<MagneticFieldMagnitudeForHydro, LightSpeedDensityCutoff>;
  static constexpr Options::String help = {
      "Computes the HLLx boundary correction term for the GRMHD system: the "
      "HLLD solver with the slow magnetosonic fronts restored."};

  Hllx() = default;
  Hllx(const Hllx&) = default;
  Hllx& operator=(const Hllx&) = default;
  Hllx(Hllx&&) = default;
  Hllx& operator=(Hllx&&) = default;
  ~Hllx() override = default;

  Hllx(double magnetic_field_magnitude_for_hydro,
       double light_speed_density_cutoff);

  /// \cond
  explicit Hllx(CkMigrateMessage* /*unused*/);
  using PUP::able::register_constructor;
  WRAPPED_PUPable_decl_template(Hllx);  // NOLINT
  /// \endcond
  void pup(PUP::er& p) override;  // NOLINT

  std::unique_ptr<BoundaryCorrection> get_clone() const override;

  using dg_package_field_tags = Hlld::dg_package_field_tags;
  using dg_package_data_temporary_tags = Hlld::dg_package_data_temporary_tags;
  using dg_package_data_primitive_tags = Hlld::dg_package_data_primitive_tags;
  using dg_package_data_volume_tags = Hlld::dg_package_data_volume_tags;
  using dg_boundary_terms_volume_tags = tmpl::list<>;

  double dg_package_data(
      gsl::not_null<Scalar<DataVector>*> packaged_tilde_d,
      gsl::not_null<Scalar<DataVector>*> packaged_tilde_ye,
      gsl::not_null<Scalar<DataVector>*> packaged_tilde_tau,
      gsl::not_null<tnsr::i<DataVector, 3, Frame::Inertial>*> packaged_tilde_s,
      gsl::not_null<tnsr::I<DataVector, 3, Frame::Inertial>*> packaged_tilde_b,
      gsl::not_null<Scalar<DataVector>*> packaged_tilde_phi,
      gsl::not_null<Scalar<DataVector>*> packaged_normal_dot_flux_tilde_d,
      gsl::not_null<Scalar<DataVector>*> packaged_normal_dot_flux_tilde_ye,
      gsl::not_null<Scalar<DataVector>*> packaged_normal_dot_flux_tilde_tau,
      gsl::not_null<tnsr::i<DataVector, 3, Frame::Inertial>*>
          packaged_normal_dot_flux_tilde_s,
      gsl::not_null<tnsr::I<DataVector, 3, Frame::Inertial>*>
          packaged_normal_dot_flux_tilde_b,
      gsl::not_null<Scalar<DataVector>*> packaged_normal_dot_flux_tilde_phi,
      gsl::not_null<Scalar<DataVector>*> packaged_largest_outgoing_char_speed,
      gsl::not_null<Scalar<DataVector>*> packaged_largest_ingoing_char_speed,
      gsl::not_null<Scalar<DataVector>*> packaged_fast_outgoing_char_speed,
      gsl::not_null<Scalar<DataVector>*> packaged_fast_ingoing_char_speed,
      gsl::not_null<tnsr::i<DataVector, 3, Frame::Inertial>*>
          packaged_interface_unit_normal,
      gsl::not_null<Scalar<DataVector>*> packaged_interface_lapse,
      gsl::not_null<Scalar<DataVector>*>
          packaged_interface_shift_plus_mesh_velocity_dot_normal,
      gsl::not_null<tnsr::ii<DataVector, 3, Frame::Inertial>*>
          packaged_interface_spatial_metric,
      gsl::not_null<Scalar<DataVector>*> packaged_rest_mass_density,
      gsl::not_null<tnsr::I<DataVector, 3, Frame::Inertial>*>
          packaged_spatial_velocity,
      gsl::not_null<Scalar<DataVector>*> packaged_pressure,
      gsl::not_null<Scalar<DataVector>*> packaged_specific_internal_energy,
      gsl::not_null<Scalar<DataVector>*> packaged_sound_speed_squared,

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
      const std::optional<tnsr::I<DataVector, 3, Frame::Inertial>>&
          mesh_velocity,
      const std::optional<Scalar<DataVector>>& normal_dot_mesh_velocity,
      const EquationsOfState::EquationOfState<true, 3>& equation_of_state)
      const;

  void dg_boundary_terms(
      gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_d,
      gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_ye,
      gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_tau,
      gsl::not_null<tnsr::i<DataVector, 3, Frame::Inertial>*>
          boundary_correction_tilde_s,
      gsl::not_null<tnsr::I<DataVector, 3, Frame::Inertial>*>
          boundary_correction_tilde_b,
      gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_phi,
      const Scalar<DataVector>& tilde_d_int,
      const Scalar<DataVector>& tilde_ye_int,
      const Scalar<DataVector>& tilde_tau_int,
      const tnsr::i<DataVector, 3, Frame::Inertial>& tilde_s_int,
      const tnsr::I<DataVector, 3, Frame::Inertial>& tilde_b_int,
      const Scalar<DataVector>& tilde_phi_int,
      const Scalar<DataVector>& normal_dot_flux_tilde_d_int,
      const Scalar<DataVector>& normal_dot_flux_tilde_ye_int,
      const Scalar<DataVector>& normal_dot_flux_tilde_tau_int,
      const tnsr::i<DataVector, 3, Frame::Inertial>&
          normal_dot_flux_tilde_s_int,
      const tnsr::I<DataVector, 3, Frame::Inertial>&
          normal_dot_flux_tilde_b_int,
      const Scalar<DataVector>& normal_dot_flux_tilde_phi_int,
      const Scalar<DataVector>& largest_outgoing_char_speed_int,
      const Scalar<DataVector>& largest_ingoing_char_speed_int,
      const Scalar<DataVector>& fast_outgoing_char_speed_int,
      const Scalar<DataVector>& fast_ingoing_char_speed_int,
      const tnsr::i<DataVector, 3, Frame::Inertial>& interface_unit_normal_int,
      const Scalar<DataVector>& interface_lapse_int,
      const Scalar<DataVector>&
          interface_shift_plus_mesh_velocity_dot_normal_int,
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
      const tnsr::i<DataVector, 3, Frame::Inertial>&
          normal_dot_flux_tilde_s_ext,
      const tnsr::I<DataVector, 3, Frame::Inertial>&
          normal_dot_flux_tilde_b_ext,
      const Scalar<DataVector>& normal_dot_flux_tilde_phi_ext,
      const Scalar<DataVector>& largest_outgoing_char_speed_ext,
      const Scalar<DataVector>& largest_ingoing_char_speed_ext,
      const Scalar<DataVector>& fast_outgoing_char_speed_ext,
      const Scalar<DataVector>& fast_ingoing_char_speed_ext,
      const tnsr::i<DataVector, 3, Frame::Inertial>& interface_unit_normal_ext,
      const Scalar<DataVector>& interface_lapse_ext,
      const Scalar<DataVector>&
          interface_shift_plus_mesh_velocity_dot_normal_ext,
      const tnsr::ii<DataVector, 3, Frame::Inertial>&
          interface_spatial_metric_ext,
      const Scalar<DataVector>& rest_mass_density_ext,
      const tnsr::I<DataVector, 3, Frame::Inertial>& spatial_velocity_ext,
      const Scalar<DataVector>& pressure_ext,
      const Scalar<DataVector>& specific_internal_energy_ext,
      const Scalar<DataVector>& sound_speed_squared_ext,
      dg::Formulation dg_formulation) const;

 private:
  friend bool operator==(const Hllx& lhs, const Hllx& rhs);

  double magnetic_field_magnitude_for_hydro_{
      std::numeric_limits<double>::signaling_NaN()};
  double light_speed_density_cutoff_{
      std::numeric_limits<double>::signaling_NaN()};
};
bool operator!=(const Hllx& lhs, const Hllx& rhs);
}  // namespace grmhd::ValenciaDivClean::BoundaryCorrections
