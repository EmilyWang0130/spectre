// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <limits>
#include <memory>
#include <optional>

#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Evolution/BoundaryCorrection.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "Options/String.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/EquationOfState.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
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
 * \brief An HLLD Riemann solver
 *
 * The five-wave solver of \cite Mignone2009. Its fan has two fast waves, two
 * rotational waves and a contact wave, with one total pressure across all of
 * it, found by a secant iteration. It resolves contact and rotational
 * discontinuities exactly, which the HLL solver does not. The fan and the
 * iteration are documented with the functions that compute them,
 * `grmhd::ValenciaDivClean::BoundaryCorrections::HlldKernel_detail`.
 *
 * The solver acts on the variables \f$\tilde{D}\f$, \f$\tilde{\tau}\f$,
 * \f$\tilde{S}_i\f$ and the part of \f$\tilde{B}^i\f$ transverse to the
 * face, at each point of the face in the frame of the normal observer,
 * `grmhd::ValenciaDivClean::BoundaryCorrections::FaceFrame_detail::FaceFrame`,
 * on any
 * background and any mesh. It is given the two sides' primitive variables
 * with the velocity and the magnetic field \f$\tilde{B}^i / \sqrt{\gamma}\f$
 * as components in the frame's orthonormal triad, whose first leg is the unit
 * normal, the sound speed squared of each side from the equation of state, and
 * one normal magnetic field for both sides. It returns the flux
 * \f$\hat{F} - w \hat{U}\f$ of its fan on the ray of the face, which moves
 * through the frame with the speed
 * \f$w = (\beta^i n_i + n_i v_g^i) / \alpha\f$, and the boundary correction
 * is that flux mapped back to the coordinate frame,
 *
 * \f{align*}{
 * G = \alpha \sqrt{\gamma} \left[\hat{F} - w \hat{U}\right]_\text{ray},
 * \f}
 *
 * with the momentum flux as a covector and the field flux as a vector. A
 * static face in flat space with Cartesian coordinates is the case
 * \f$\alpha = 1\f$, \f$\sqrt{\gamma} = 1\f$, \f$w = 0\f$. The equation of
 * state enters in two more places: the enthalpy density
 * \f$\rho (1 + \epsilon) + p\f$ of each side, and the first guess of the
 * iteration, which takes the state of the HLL fan to be an ideal gas with the
 * mean of the two sides' \f$1 + p / (\rho \epsilon)\f$ as its adiabatic index.
 *
 * The divergence cleaning pair \f$(\tilde{\Phi}, n_i \tilde{B}^i)\f$
 * decouples from the rest of the system in the Riemann problem at a face and
 * propagates at the speed of light. It takes the HLL flux with the
 * light-speed bounds \f$\pm\alpha - \beta^i n_i - n_i v_g^i\f$, as in
 * `grmhd::ValenciaDivClean::BoundaryCorrections::Hll`, or with the hydro
 * speeds on a face without a magnetic field (see `LargestOutgoingCharSpeed`).
 * The normal magnetic field handed to the solver is the state of that fan on
 * the ray of the face, as in \cite Dedner2002. That is its middle state where
 * the ray lies inside the pair's fan, and the upwind side's own field where it
 * does not. \f$\tilde{D} Y_e\f$ takes the HLL flux with the two sides'
 * fast-magnetosonic bounds.
 *
 * Each face is solved in the orientation whose unit normal covector is
 * lexicographically positive, and the element whose outward normal is the
 * opposite one takes the result with the other sign. The two elements that
 * share a face then evaluate the same expressions on the same numbers, so
 * the fluxes of \f$\tilde{D}\f$, \f$\tilde{\tau}\f$, \f$\tilde{S}_i\f$ and
 * \f$\tilde{B}^i\f$ are antisymmetric under the exchange of the two sides to
 * the last bit, although the iteration is not.
 *
 * A point of the face keeps the HLL flux for every variable
 * - where the solver finds no admissible fan (see
 *   `HlldKernel_detail::hlld_flux`);
 * - where the frame of the face cannot be built (see
 *   `FaceFrame_detail::make_face_frame`);
 * - where a side has a rest mass density, a specific internal energy or a
 *   pressure that is not positive, or a speed in the frame that is not below
 *   the speed of light;
 * - where the rest mass density of a side is at or below
 *   `LightSpeedDensityCutoff`;
 * - where the solver's flux is not finite.
 *
 * In the HLL flux the part of the magnetic field transverse to the face takes
 * the fast-magnetosonic bounds and its normal part the light-speed bounds,
 * split with the frame's normal covector and recombined with its normal
 * vector. Where the frame cannot be built, the whole field takes the
 * light-speed bounds. A side whose rest mass density is at or below
 * `LightSpeedDensityCutoff` packages the light speeds as both of its pairs of
 * bounds (see `LargestOutgoingCharSpeed`). Where the face's two pairs of
 * bounds then agree, as when the two sides share the metric, the split would
 * change the flux only by round-off: there the whole field takes the
 * light-speed bounds, and the frame is not built.
 *
 * \note
 * - In the strong form the `dg_boundary_terms` function returns
 *   \f$G - F_\text{int}\f$.
 */
class Hlld final : public evolution::BoundaryCorrection {
 public:
  /// @{
  /// The estimated wave-speed bounds of this side, used by the HLL flux.
  /// - `LargestOutgoingCharSpeed` and `LargestIngoingCharSpeed` are used for
  ///   the divergence cleaning pair and are the light speeds
  ///   \f$\pm\alpha - \beta^i n_i - n_i v_g^i\f$.
  /// - `FastOutgoingCharSpeed` and `FastIngoingCharSpeed` are used for all
  ///   other variables and bound the fast-magnetosonic speeds.
  ///
  /// The two pairs are the same in two cases.
  /// - Atmosphere: at points where the rest mass density is at most
  ///   `LightSpeedDensityCutoff`, both are the light speeds.
  /// - Hydro: on a face where the magnitude of \f$\tilde{B}^i\f$ never exceeds
  ///   `MagneticFieldMagnitudeForHydro`, both are the hydro speeds at all
  ///   points outside the atmosphere.
  struct LargestOutgoingCharSpeed : db::SimpleTag {
    using type = Scalar<DataVector>;
  };
  struct LargestIngoingCharSpeed : db::SimpleTag {
    using type = Scalar<DataVector>;
  };
  struct FastOutgoingCharSpeed : db::SimpleTag {
    using type = Scalar<DataVector>;
  };
  struct FastIngoingCharSpeed : db::SimpleTag {
    using type = Scalar<DataVector>;
  };
  /// @}
  /// The unit normal covector of this side.
  struct InterfaceUnitNormal : db::SimpleTag {
    using type = tnsr::i<DataVector, 3, Frame::Inertial>;
  };
  /// @{
  /// The geometry of this side: the lapse, \f$\beta^i n_i + n_i v_g^i\f$
  /// with this side's outward normal and \f$v_g\f$ the mesh velocity, and the
  /// spatial metric.
  struct InterfaceLapse : db::SimpleTag {
    using type = Scalar<DataVector>;
  };
  struct InterfaceShiftPlusMeshVelocityDotNormal : db::SimpleTag {
    using type = Scalar<DataVector>;
  };
  struct InterfaceSpatialMetric : db::SimpleTag {
    using type = tnsr::ii<DataVector, 3, Frame::Inertial>;
  };
  /// @}

  struct MagneticFieldMagnitudeForHydro {
    static constexpr Options::String help = {
        "When the magnetic field is below this value we use the hydro "
        "characteristic speeds in the HLL flux."};
    using type = double;
  };
  struct LightSpeedDensityCutoff {
    static constexpr Options::String help = {
        "When the density is below this value we just use the light speed for "
        "the characteristic speeds, and the HLL flux for all variables."};
    using type = double;
  };
  using options =
      tmpl::list<MagneticFieldMagnitudeForHydro, LightSpeedDensityCutoff>;
  static constexpr Options::String help = {
      "Computes the HLLD boundary correction term for the GRMHD system."};

  Hlld() = default;
  Hlld(const Hlld&) = default;
  Hlld& operator=(const Hlld&) = default;
  Hlld(Hlld&&) = default;
  Hlld& operator=(Hlld&&) = default;
  ~Hlld() override = default;

  Hlld(double magnetic_field_magnitude_for_hydro,
       double light_speed_density_cutoff);

  /// \cond
  explicit Hlld(CkMigrateMessage* /*unused*/);
  using PUP::able::register_constructor;
  WRAPPED_PUPable_decl_template(Hlld);  // NOLINT
  /// \endcond
  void pup(PUP::er& p) override;  // NOLINT

  std::unique_ptr<BoundaryCorrection> get_clone() const override;

  using dg_package_field_tags = tmpl::list<
      Tags::TildeD, Tags::TildeYe, Tags::TildeTau,
      Tags::TildeS<Frame::Inertial>, Tags::TildeB<Frame::Inertial>,
      Tags::TildePhi, ::Tags::NormalDotFlux<Tags::TildeD>,
      ::Tags::NormalDotFlux<Tags::TildeYe>,
      ::Tags::NormalDotFlux<Tags::TildeTau>,
      ::Tags::NormalDotFlux<Tags::TildeS<Frame::Inertial>>,
      ::Tags::NormalDotFlux<Tags::TildeB<Frame::Inertial>>,
      ::Tags::NormalDotFlux<Tags::TildePhi>, LargestOutgoingCharSpeed,
      LargestIngoingCharSpeed, FastOutgoingCharSpeed, FastIngoingCharSpeed,
      InterfaceUnitNormal, InterfaceLapse,
      InterfaceShiftPlusMeshVelocityDotNormal, InterfaceSpatialMetric,
      hydro::Tags::RestMassDensity<DataVector>,
      hydro::Tags::SpatialVelocity<DataVector, 3>,
      hydro::Tags::Pressure<DataVector>,
      hydro::Tags::SpecificInternalEnergy<DataVector>,
      hydro::Tags::SoundSpeedSquared<DataVector>>;
  using dg_package_data_temporary_tags = tmpl::list<
      gr::Tags::Lapse<DataVector>, gr::Tags::Shift<DataVector, 3>,
      hydro::Tags::SpatialVelocityOneForm<DataVector, 3, Frame::Inertial>,
      gr::Tags::SpatialMetric<DataVector, 3, Frame::Inertial>>;
  using dg_package_data_primitive_tags =
      tmpl::list<hydro::Tags::RestMassDensity<DataVector>,
                 hydro::Tags::ElectronFraction<DataVector>,
                 hydro::Tags::Temperature<DataVector>,
                 hydro::Tags::SpatialVelocity<DataVector, 3>>;
  using dg_package_data_volume_tags =
      tmpl::list<hydro::Tags::GrmhdEquationOfState>;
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
      /*mesh_velocity*/,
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
  friend bool operator==(const Hlld& lhs, const Hlld& rhs);

  double magnetic_field_magnitude_for_hydro_{
      std::numeric_limits<double>::signaling_NaN()};
  double light_speed_density_cutoff_{
      std::numeric_limits<double>::signaling_NaN()};
};
bool operator!=(const Hlld& lhs, const Hlld& rhs);
}  // namespace grmhd::ValenciaDivClean::BoundaryCorrections
