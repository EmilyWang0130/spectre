// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/SpecialRelativisticMhd.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "Utilities/Gsl.hpp"

/// \cond
class DataVector;
/// \endcond

/*!
 * \brief The routine that raises a special-relativistic Riemann solver to the
 * faces of the GRMHD system on any background.
 *
 * At each point of a face the routine builds the frame of the normal observer
 * from the geometry of both sides (`FaceFrame_detail::make_face_frame`),
 * writes the two sides' states in its orthonormal triad, finds the state of
 * the divergence cleaning pair on the ray of the face, and maps the solver's
 * flux on that ray back to the coordinate frame. Where the solver cannot be
 * used it keeps the HLL flux. A solver hands it a `Kernel`, the
 * special-relativistic solver at one point; everything else is the same for
 * every solver.
 */
namespace grmhd::ValenciaDivClean::BoundaryCorrections::FaceRoutine_detail {
/*!
 * \brief The packaged data of one side of a face that the routine reads.
 *
 * - The conserved variables and their fluxes along this side's outward unit
 *   normal.
 * - The coordinate speeds along this side's normal that bound the HLL flux:
 *   the light speeds \f$\pm\alpha - \beta^i n_i - n_i v_g^i\f$ for the
 *   divergence cleaning pair (or the hydro speeds on a face without a
 *   magnetic field) and bounds of the fast-magnetosonic speeds for all other
 *   variables, both the light speeds at or below the density cutoff.
 * - The geometry: this side's unit normal covector, lapse,
 *   \f$\beta^i n_i + n_i v_g^i\f$ with \f$v_g\f$ the mesh velocity, and
 *   spatial metric.
 * - The primitive variables and the sound speed squared from the equation of
 *   state.
 */
struct PackagedSide {
  gsl::not_null<const Scalar<DataVector>*> tilde_d;
  gsl::not_null<const Scalar<DataVector>*> tilde_ye;
  gsl::not_null<const Scalar<DataVector>*> tilde_tau;
  gsl::not_null<const tnsr::i<DataVector, 3, Frame::Inertial>*> tilde_s;
  gsl::not_null<const tnsr::I<DataVector, 3, Frame::Inertial>*> tilde_b;
  gsl::not_null<const Scalar<DataVector>*> tilde_phi;
  gsl::not_null<const Scalar<DataVector>*> normal_dot_flux_tilde_d;
  gsl::not_null<const Scalar<DataVector>*> normal_dot_flux_tilde_ye;
  gsl::not_null<const Scalar<DataVector>*> normal_dot_flux_tilde_tau;
  gsl::not_null<const tnsr::i<DataVector, 3, Frame::Inertial>*>
      normal_dot_flux_tilde_s;
  gsl::not_null<const tnsr::I<DataVector, 3, Frame::Inertial>*>
      normal_dot_flux_tilde_b;
  gsl::not_null<const Scalar<DataVector>*> normal_dot_flux_tilde_phi;
  gsl::not_null<const Scalar<DataVector>*> largest_outgoing_char_speed;
  gsl::not_null<const Scalar<DataVector>*> largest_ingoing_char_speed;
  gsl::not_null<const Scalar<DataVector>*> fast_outgoing_char_speed;
  gsl::not_null<const Scalar<DataVector>*> fast_ingoing_char_speed;
  gsl::not_null<const tnsr::i<DataVector, 3, Frame::Inertial>*>
      interface_unit_normal;
  gsl::not_null<const Scalar<DataVector>*> interface_lapse;
  gsl::not_null<const Scalar<DataVector>*>
      interface_shift_plus_mesh_velocity_dot_normal;
  gsl::not_null<const tnsr::ii<DataVector, 3, Frame::Inertial>*>
      interface_spatial_metric;
  gsl::not_null<const Scalar<DataVector>*> rest_mass_density;
  gsl::not_null<const tnsr::I<DataVector, 3, Frame::Inertial>*>
      spatial_velocity;
  gsl::not_null<const Scalar<DataVector>*> pressure;
  gsl::not_null<const Scalar<DataVector>*> specific_internal_energy;
  gsl::not_null<const Scalar<DataVector>*> sound_speed_squared;
};

/*!
 * \brief The special-relativistic Riemann solver that the routine runs at a
 * point of a face.
 *
 * `solve` writes the flux \f$F - w U\f$ of the solver's fan on the ray of
 * speed \f$w\f$ = `ray_speed`, in the routine's triad, whose first leg is the
 * unit normal (`SpecialRelativisticMhd_detail`). `left` and `right` are the
 * states behind and ahead of the normal, and `normal_magnetic_field` is the
 * normal field of both. `adiabatic_index` is the mean of the two sides'
 * \f$1 + p / (\rho \epsilon)\f$. The routine keeps the HLL flux where the
 * flux written is not finite. Floating-point exceptions do not trap while
 * `solve` runs.
 */
class Kernel {
 public:
  Kernel() = default;
  Kernel(const Kernel&) = default;
  Kernel& operator=(const Kernel&) = default;
  Kernel(Kernel&&) = default;
  Kernel& operator=(Kernel&&) = default;
  virtual ~Kernel() = default;

  virtual void solve(
      gsl::not_null<SpecialRelativisticMhd_detail::StateVector*> flux,
      const SpecialRelativisticMhd_detail::PrimitiveState& left,
      const SpecialRelativisticMhd_detail::PrimitiveState& right,
      double normal_magnetic_field, double adiabatic_index,
      double ray_speed) const = 0;
};

/*!
 * \brief The boundary correction of the solver whose kernel is `kernel`.
 *
 * Every variable takes the HLL flux with the two sides' bounds, combined as
 * \f$\lambda_\mathrm{max} = \max(0, \lambda^+_\mathrm{int},
 * -\lambda^-_\mathrm{ext})\f$ and \f$\lambda_\mathrm{min} = \min(0,
 * \lambda^-_\mathrm{int}, -\lambda^+_\mathrm{ext})\f$: the divergence cleaning
 * pair \f$(\tilde{\Phi}, n_i \tilde{B}^i)\f$ the light-speed bounds,
 * everything else the fast-magnetosonic bounds. The normal part of the
 * magnetic field is split off with the frame's normal covector and
 * recombined with its normal vector; where the frame cannot be built, the
 * whole field takes the light-speed bounds. Where the rest mass density of a
 * side is at or below `light_speed_density_cutoff` and the face's two pairs
 * of bounds agree, as when the two sides share the metric, the split would
 * change the flux only by round-off: there too the whole field takes the
 * light-speed bounds, and the frame is not built.
 *
 * The kernel's flux replaces the HLL flux of \f$\tilde{D}\f$,
 * \f$\tilde{\tau}\f$, \f$\tilde{S}_i\f$ and \f$\tilde{B}^i\f$ at the points
 * where the frame can be built, where both sides have a positive rest mass
 * density, specific internal energy and pressure and a speed below that of
 * light in the frame, where the rest mass density of both sides is above
 * `light_speed_density_cutoff`, and where the kernel's flux is finite. The
 * normal field handed to the kernel is the state of the cleaning pair's fan
 * on the ray of the face, and the flux of the normal field is the pair's.
 * Each face is solved in the orientation whose unit normal covector is
 * lexicographically positive, so the two elements that share a face compute
 * fluxes that are antisymmetric to the last bit.
 *
 * In the strong form the boundary correction is the flux minus the
 * interior's normal flux.
 */
void boundary_terms(
    gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_d,
    gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_ye,
    gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_tau,
    gsl::not_null<tnsr::i<DataVector, 3, Frame::Inertial>*>
        boundary_correction_tilde_s,
    gsl::not_null<tnsr::I<DataVector, 3, Frame::Inertial>*>
        boundary_correction_tilde_b,
    gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_phi,
    const PackagedSide& interior_side, const PackagedSide& exterior_side,
    const Kernel& kernel, double light_speed_density_cutoff,
    dg::Formulation dg_formulation);
}  // namespace grmhd::ValenciaDivClean::BoundaryCorrections::FaceRoutine_detail
