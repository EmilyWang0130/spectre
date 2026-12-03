// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <optional>

/// \cond
namespace gsl {
template <typename T>
class not_null;
}  // namespace gsl
/// \endcond

/*!
 * \brief The special-relativistic MHD system at one face point, in an
 * orthonormal frame whose first leg is the unit normal of the face.
 *
 * These are the pieces the multi-state Riemann solvers of
 * `grmhd::ValenciaDivClean` share. Nothing here knows about a metric: on a
 * curved background the caller hands over the components of the velocity and
 * of the magnetic field in the orthonormal frame of the normal observer.
 *
 * The normal magnetic field \f$B^n\f$ is a parameter of the one-dimensional
 * problem, not a variable, so it is passed beside the states and is the same
 * on both sides of a face. The state vector is
 *
 * \f{align*}{
 *   U = (D, S_n, S_{t_1}, S_{t_2}, \tau, B^{t_1}, B^{t_2}),
 * \f}
 *
 * with \f$\tau = E - D\f$, and its flux along the normal is \f$F(U)\f$ with
 * the total pressure inside the normal momentum flux. In terms of
 * \f$b^2 = B^2 (1 - v^2) + (v \cdot B)^2\f$, the total enthalpy density
 * \f$w = \rho h + b^2\f$ and the total pressure \f$p_T = p + b^2 / 2\f$,
 *
 * \f{align*}{
 *   D &= \rho W, \\
 *   S_k &= (\rho h W^2 + B^2) v_k - (v \cdot B) B_k, \\
 *   \tau &= \rho h W^2 + B^2 - p_T - D, \\
 *   F(D) &= D v_n, \\
 *   F(S_k) &= S_k v_n - B^n \left[B_k / W^2 + (v \cdot B) v_k\right]
 *             + p_T \delta_{kn}, \\
 *   F(\tau) &= S_n - D v_n, \\
 *   F(B^{t}) &= B^{t} v_n - B^n v_{t}.
 * \f}
 *
 * These are Eqs. (7) and (8) of \cite Mignone2009 with the rest-mass energy
 * taken out of the energy.
 */
namespace grmhd::ValenciaDivClean::SpecialRelativisticMhd_detail {
/// The number of components of the state vector.
inline constexpr size_t number_of_components = 7;

/// The state vector \f$(D, S_n, S_{t_1}, S_{t_2}, \tau, B^{t_1}, B^{t_2})\f$
/// or its flux.
using StateVector = std::array<double, number_of_components>;

/// @{
/// Indices into a `StateVector`.
inline constexpr size_t density_index = 0;
inline constexpr size_t normal_momentum_index = 1;
inline constexpr size_t first_transverse_momentum_index = 2;
inline constexpr size_t second_transverse_momentum_index = 3;
inline constexpr size_t energy_index = 4;
inline constexpr size_t first_transverse_field_index = 5;
inline constexpr size_t second_transverse_field_index = 6;
/// @}

/*!
 * \brief The primitive state on one side of a face.
 *
 * The specific internal energy, the pressure and the sound speed squared come
 * from the equation of state of the evolution; the solvers need nothing else
 * from it. The enthalpy density is
 * \f$\rho h = \rho (1 + \epsilon) + p\f$. The components of `velocity` are
 * (normal, first transverse, second transverse).
 */
struct PrimitiveState {
  double rest_mass_density;
  double specific_internal_energy;
  double pressure;
  double sound_speed_squared;
  std::array<double, 3> velocity;
  std::array<double, 2> transverse_magnetic_field;
};

/*!
 * \brief The state vector and its normal flux; returns the total pressure
 * \f$p_T = p + b^2 / 2\f$.
 *
 * The energy \f$\tau\f$ is assembled without the cancellation of
 * \f$\rho h W^2 - \rho W\f$ at small velocities.
 */
double state_and_flux(gsl::not_null<StateVector*> state,
                      gsl::not_null<StateVector*> flux,
                      const PrimitiveState& primitives,
                      double normal_magnetic_field);

/*!
 * \brief The four magnetosonic speeds of a state along the normal, ordered
 * as (fast left-going, slow left-going, slow right-going, fast right-going).
 *
 * They are the roots \f$\lambda\f$ of the quartic
 *
 * \f{align*}{
 *   \rho h (1 - c_s^2) a^4 - (b^2 + \rho h c_s^2) a^2 G
 *   + c_s^2 \mathcal{B}^2 G = 0,
 * \f}
 *
 * with \f$a = W (v_n - \lambda)\f$, \f$\mathcal{B} = b^n - \lambda b^0\f$ and
 * \f$G = 1 - \lambda^2\f$. Each fast speed is found by Newton's method from its
 * bound (`fast_speed_bounds`), which lies outside the fast speed, so that the
 * iteration approaches the root from outside. Each slow speed lies
 * between \f$v_n\f$ and the Alfv&eacute;n speed of its side and is found
 * there by a bracketed Newton iteration.
 *
 * Returns `std::nullopt` if the state has no such speeds: a velocity at or
 * above the speed of light, a sound speed squared outside \f$[0, 1]\f$, an
 * enthalpy density that is not positive, anything not finite, or an iteration
 * for a fast speed that does not converge. The iteration for a slow speed is
 * bracketed and ends at its last iterate. Nothing is thrown.
 */
std::optional<std::array<double, 4>> magnetosonic_speeds(
    const PrimitiveState& primitives, double normal_magnetic_field);

/*!
 * \brief Bounds of the two fast magnetosonic speeds of a state along the
 * normal, (left-going, right-going),
 *
 * \f{align*}{
 *   \lambda^\pm = \frac{v_n (1 - a^2) \pm \sqrt{a^2 (1 - v^2)
 *   \left[1 - v^2 a^2 - v_n^2 (1 - a^2)\right]}}{1 - v^2 a^2},
 * \f}
 *
 * with \f$a^2 = c_s^2 + v_A^2 (1 - c_s^2)\f$ and
 * \f$v_A^2 = b^2 / (b^2 + \rho h)\f$, clamped to \f$[-1, 1]\f$.
 *
 * In the fluid frame \f$a\f$ is the fast speed across the field, the largest
 * in any direction, so the bounds lie outside the fast speeds of
 * `magnetosonic_speeds`. They are the fast speeds of
 * `grmhd::ValenciaDivClean::characteristic_speeds_approximate_mhd` and of
 * `grmhd::ValenciaDivClean::BoundaryCorrections::Hll`, in an orthonormal
 * frame. Where the field lies along the normal, the bounds exceed the
 * Alfv&eacute;n speeds by \f$c_s^2 (1 - v_A^2)\f$ in \f$a^2\f$ in the fluid
 * frame, while the fast speeds equal them where \f$v_A > c_s\f$.
 *
 * Returns `std::nullopt` if the state has none: a velocity at or above the
 * speed of light, a sound speed squared outside \f$[0, 1]\f$, an enthalpy
 * density that is not positive, or anything not finite. Nothing is thrown.
 */
std::optional<std::array<double, 2>> fast_speed_bounds(
    const PrimitiveState& primitives, double normal_magnetic_field);

/// The flux \f$F - w U\f$ through a face that moves with the speed
/// \f$w\f$ = `ray_speed`, of a state vector `state` with the flux `flux`.
StateVector flux_on_ray(const StateVector& state, const StateVector& flux,
                        double ray_speed);

/*!
 * \brief The state of the HLL fan between the speeds `left_speed` and
 * `right_speed`,
 * \f$U^\mathrm{hll} = (\lambda_R U_R - \lambda_L U_L + F_L - F_R) /
 * (\lambda_R - \lambda_L)\f$.
 */
StateVector hll_state(const StateVector& left_state,
                      const StateVector& left_flux,
                      const StateVector& right_state,
                      const StateVector& right_flux, double left_speed,
                      double right_speed);

/*!
 * \brief The flux of the HLL fan between the speeds `left_speed` and
 * `right_speed`,
 * \f$F^\mathrm{hll} = [\lambda_R F_L - \lambda_L F_R + \lambda_L \lambda_R
 * (U_R - U_L)] / (\lambda_R - \lambda_L)\f$.
 */
StateVector hll_flux(const StateVector& left_state,
                     const StateVector& left_flux,
                     const StateVector& right_state,
                     const StateVector& right_flux, double left_speed,
                     double right_speed);

/*!
 * \brief The total pressure \f$p + b^2 / 2\f$ of the ideal-gas state that has
 * the state vector `state`, or `std::nullopt` if there is none.
 *
 * The primitive variables are recovered by Newton's method on
 * \f$z = \rho h W^2\f$ (written for \f$z - D\f$ so that small velocities lose
 * no digits), with \f$\rho h = \rho + \Gamma p / (\Gamma - 1)\f$:
 *
 * \f{align*}{
 *   v^2(z) &= \frac{S^2 z^2 + (S \cdot B)^2 (2 z + B^2)}
 *                  {z^2 (z + B^2)^2}, \\
 *   0 &= z - p(z) + \frac{B^2}{2}
 *        + \frac{B^2 S^2 - (S \cdot B)^2}{2 (z + B^2)^2} - (\tau + D).
 * \f}
 *
 * It is used for the state of the HLL fan, which need not be physical: the
 * result is empty if the iteration leaves \f$v^2 < 1\f$, does not converge,
 * or ends at a pressure or a density that is not positive. Nothing is thrown.
 */
std::optional<double> ideal_gas_total_pressure(const StateVector& state,
                                               double normal_magnetic_field,
                                               double adiabatic_index);
}  // namespace grmhd::ValenciaDivClean::SpecialRelativisticMhd_detail
