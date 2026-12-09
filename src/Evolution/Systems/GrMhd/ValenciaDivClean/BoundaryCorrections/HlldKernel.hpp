// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <optional>

#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/SpecialRelativisticMhd.hpp"

/// \cond
namespace gsl {
template <typename T>
class not_null;
}  // namespace gsl
/// \endcond

/*!
 * \brief The five-wave HLLD Riemann solver of \cite Mignone2009 for
 * special-relativistic MHD, as functions of two states in an orthonormal
 * frame.
 *
 * The fan has two fast waves with the speeds \f$\lambda_L\f$ and
 * \f$\lambda_R\f$, two rotational waves and a contact wave. One total
 * pressure \f$p\f$ holds across all of it. For a trial \f$p\f$ the states
 * behind the fast waves follow from the jump conditions
 * (`fast_wave_state`), the rotational waves carry the vector \f$K\f$ of
 * each side unchanged, and the magnetic field between them follows from the
 * conservation of the field across the two rotational waves. The pressure is
 * the root of the jump of the normal velocity across the contact wave
 * (`evaluate_fan`), found by a secant iteration (`find_root`) from a seed
 * (`seed_pressure`). The flux is then sampled on a ray (`sample_fan`). Where
 * no admissible root is found the flux is that of the HLL fan on the same
 * ray. `hlld_flux` strings these together.
 *
 * The functions take the speed \f$w\f$ of the ray on which the fan is
 * sampled and return \f$F - w U\f$ of the region that contains it, the flux
 * through a face that moves with speed \f$w\f$. A static face in flat space
 * has \f$w = 0\f$.
 *
 * The constants of the seed, the secant iteration and the admissibility
 * tests are listed below. Where they differ from \cite Mignone2009: the paper
 * gives `quadratic_seed_threshold` as 0.1, with the total pressure of the HLL
 * state in the denominator, quotes a relative accuracy of \f$10^{-6}\f$ for
 * the iteration, and states the ordering conditions of its Eq. (54) as strict
 * inequalities. The tolerance of the root and the number of trial pressures
 * are those of \cite Fields2026, and `find_root` names what else it adds to
 * the paper's iteration.
 */
namespace grmhd::ValenciaDivClean::BoundaryCorrections::HlldKernel_detail {
/// The seed is the root of the quadratic of the \f$B^n \to 0\f$ limit where
/// \f$(B^n)^2 / \max(p_L, p_R)\f$ of the two input states' total pressures
/// is below this.
inline constexpr double quadratic_seed_threshold = 0.01;
/// A seed whose residual is smaller than this in magnitude is the root.
inline constexpr double seed_residual_tolerance = 1.0e-12;
/// The first trial pressure of the secant iteration is the seed times this.
inline constexpr double first_trial_factor = 1.025;
/// The first trial pressure of the second attempt, made where the first
/// attempt fails at its first trial pressure: at a plasma beta below about
/// \f$10^{-3}\f$ a change of the total pressure by 2.5 per cent is a large
/// change of the state.
inline constexpr double retry_trial_factor = 1.0 + 1.0e-4;
/// The iteration stops when a step is smaller than this fraction of the new
/// pressure.
inline constexpr double pressure_step_tolerance = 1.0e-5;
/// The iteration stops when the residual at the last trial pressure is
/// smaller than this in magnitude.
inline constexpr double residual_tolerance = 1.0e-6;
/// The pressure the iteration stops at is the root only where the residual
/// there is smaller than this in magnitude; elsewhere the iteration goes on.
/// This is the tolerance of the secant iteration of \cite Fields2026, which
/// stops on the residual alone. A stop on the step is not enough: at a low
/// plasma beta, where \f$p\,|df/dp| \gg 0.1\f$, a relative step of
/// `pressure_step_tolerance` leaves residuals far above `residual_tolerance`.
inline constexpr double root_residual_tolerance = 1.0e-12;
/// The iteration gives up at a trial pressure beyond this many, the number of
/// iterations \cite Fields2026 allow their secant. At a low plasma beta, 7
/// trial pressures often end before the residual is below
/// `root_residual_tolerance`.
inline constexpr size_t max_trial_pressures = 15;
/// The iteration gives up if the residual grows in magnitude from one trial
/// pressure to the next, beyond this many trial pressures.
inline constexpr size_t trials_before_growth_test = 4;
/// A step to a negative pressure is replaced by this pressure.
inline constexpr double negative_pressure_replacement = 1.0e-6;
/// Takes the place of the difference of the two rotational wave speeds,
/// which divides the field between them, where that difference is zero, and
/// only there. Added to the difference wherever it multiplies the normal
/// field and \f$\eta\f$, a constant of this size would leave a residual of
/// about \f$-10^{-12} (B^t)^2 / \rho h\f$ at the exact root of two identical
/// states at rest, independent of \f$B^n\f$: as \f$B^n \to 0\f$ the
/// iteration would stop off the root, and the flux would depend on the
/// orientation of the face.
inline constexpr double rotational_speed_difference_offset = 1.0e-12;
/// The slack of the four tests on the order of the waves that are not
/// strict, and of the two tests that place the ray relative to the
/// rotational waves.
inline constexpr double wave_order_slack = 1.0e-6;

/// The side of the face a fast wave belongs to.
enum class Side { Left, Right };

/*!
 * \brief The vector \f$R = \lambda U - F\f$ of an input state for its fast
 * wave of speed \f$\lambda\f$, Eq. (12) of \cite Mignone2009.
 *
 * The energy component is that of the energy with the rest mass,
 * \f$R_E = R_\tau + R_D\f$, as in the paper, and the momentum flux contains
 * the total pressure.
 */
struct JumpVector {
  double density;
  std::array<double, 3> momentum;
  double energy;
  std::array<double, 2> transverse_magnetic_field;
};

/// The vector \f$R = \lambda U - F\f$ from a state vector, its flux and the
/// wave speed.
JumpVector jump_vector(const SpecialRelativisticMhd_detail::StateVector& state,
                       const SpecialRelativisticMhd_detail::StateVector& flux,
                       double speed);

/*!
 * \brief The state behind a fast wave for a trial total pressure.
 *
 * The velocity is Eqs. (23) to (25) of \cite Mignone2009 with their
 * \f$A\f$, \f$G\f$, \f$C\f$, \f$Q\f$ and \f$X\f$, the total enthalpy density
 * \f$w\f$ is Eq. (31), the transverse field is Eq. (21) with the velocity
 * inserted,
 *
 * \f{align*}{
 *   B^t = -\frac{R_{B^t} (\lambda p + R_E) - B^n R_{m^t}}{A},
 * \f}
 *
 * \f$\eta = \pm \mathrm{sign}(B^n) \sqrt{w}\f$ (plus on the right, minus on
 * the left; the sign of a vanishing \f$B^n\f$ is taken as negative) is
 * Eq. (35) and \f$K\f$ is Eq. (43). The normal component of \f$K\f$ is the
 * speed of the rotational wave of that side.
 */
struct FastWaveState {
  std::array<double, 3> velocity;
  std::array<double, 2> transverse_magnetic_field;
  double total_enthalpy_density;
  double eta;
  std::array<double, 3> k;
};

/*!
 * \brief Compute the state behind the fast wave of speed `speed` from the
 * jump vector of its input state and the trial total pressure.
 *
 * Returns `false` where the total enthalpy density is negative.
 * Then only `total_enthalpy_density` of the result is set, and the trial
 * pressure is not admissible.
 */
bool fast_wave_state(gsl::not_null<FastWaveState*> result,
                     const JumpVector& jump, double speed,
                     double normal_magnetic_field, double total_pressure,
                     Side side);

/*!
 * \brief The fan at a trial total pressure.
 *
 * `rotational_speed_difference` is
 * \f$\Delta K = K^n_R - K^n_L\f$, or `rotational_speed_difference_offset`
 * where that is zero; the same \f$\Delta K\f$ is used throughout.
 * `contact_field` holds \f$\Delta K\f$ times the field between the rotational
 * waves: \f$B^n \Delta K\f$ and the numerator of Eq. (45) of
 * \cite Mignone2009. `contact_normal_velocity` holds the normal velocity on
 * each side of the contact wave, Eq. (47) with \f$\Delta K\f$ multiplied
 * through. `residual` is the left one minus the right one, which Eq. (48)
 * sets to zero, and `contact_speed` is their mean.
 *
 * `admissible` is the result of eight tests,
 *
 * \f{align*}{
 *   v^n_{cL} - K^n_L &> -\varepsilon, & K^n_R - v^n_{cR} &> -\varepsilon, \\
 *   \lambda_L &< v^n_{aL}, & \lambda_R &> v^n_{aR}, \\
 *   w_L &> p, & w_R &> p, \\
 *   K^n_L - \lambda_L &> -\varepsilon, & \lambda_R - K^n_R &> -\varepsilon,
 * \f}
 *
 * with \f$\varepsilon\f$ = `wave_order_slack`: the six conditions of
 * Eq. (54), two of them with the slack, and the order of each rotational
 * wave and its fast wave. A quantity that is not a number fails its test.
 *
 * The residual also vanishes where the two rotational waves coincide,
 * \f$\Delta K = 0\f$, and the field between them diverges. That root is no
 * solution, but its two contact conditions sit at their limit there and pass
 * with the slack, so the kernel can accept it at strong fields and as the
 * normal field vanishes: on random faces, on about 2 per cent of the fans with
 * \f$|B^n| \lesssim 2 \times 10^{-6}\f$, whose flux then differs from the
 * solution's at first order in \f$B^n\f$, and on 13 of \f$10^4\f$ faces with
 * fields up to 10 at pressures down to \f$10^{-3}\f$, mostly with large
 * jumps; on none of \f$4 \times 10^5\f$ faces with jumps up to 30 per cent
 * and plasma betas down to about \f$10^{-3}\f$.
 */
struct Fan {
  double total_pressure;
  FastWaveState left;
  FastWaveState right;
  double rotational_speed_difference;
  std::array<double, 3> contact_field;
  std::array<double, 2> contact_normal_velocity;
  double contact_speed;
  double residual;
  bool admissible;
};

/// Evaluate the fan and the residual at a trial total pressure.
Fan evaluate_fan(const JumpVector& left_jump, const JumpVector& right_jump,
                 double left_speed, double right_speed,
                 double normal_magnetic_field, double total_pressure);

/*!
 * \brief The first guess of the total pressure, Eq. (53) of
 * \cite Mignone2009.
 *
 * Where \f$(B^n)^2 / \max(p_L, p_R) <\f$ `quadratic_seed_threshold` it is the
 * positive root of Eq. (55),
 *
 * \f{align*}{
 *   p^2 + (E^\mathrm{hll} - F^\mathrm{hll}_{m^n}) p
 *   + m^{n,\mathrm{hll}} F^\mathrm{hll}_E
 *   - F^\mathrm{hll}_{m^n} E^\mathrm{hll} = 0,
 * \f}
 *
 * and `from_quadratic` is set. Elsewhere it is the total pressure of the
 * state of the HLL fan, recovered for an ideal gas with the given adiabatic
 * index (`SpecialRelativisticMhd_detail::ideal_gas_total_pressure`). Empty
 * where the quadratic has no real root or the HLL state has no primitive state.
 */
std::optional<double> seed_pressure(
    gsl::not_null<bool*> from_quadratic,
    const SpecialRelativisticMhd_detail::StateVector& hll_state,
    const SpecialRelativisticMhd_detail::StateVector& hll_flux,
    double normal_magnetic_field, double left_total_pressure,
    double right_total_pressure, double adiabatic_index);

/*!
 * \brief The root of the residual by a secant iteration from the seed, or
 * nothing where the iteration fails.
 *
 * The residual is evaluated at the seed; a seed
 * that is not admissible fails, and a seed whose residual is below
 * `seed_residual_tolerance` is the root. Otherwise the first trial pressure
 * is `first_trial_factor` times the seed and each further one is a secant
 * step from the last two, a negative one replaced by
 * `negative_pressure_replacement`. The iteration fails at a trial pressure
 * that is not admissible, whose residual is not a number, that comes after
 * `max_trial_pressures` others, or that comes after
 * `trials_before_growth_test` others and has a larger residual than the one
 * before. It stops after a step smaller than `pressure_step_tolerance` times
 * the new pressure, or from a trial pressure whose residual is below
 * `residual_tolerance`.
 *
 * After a stop:
 * - the fan is evaluated at the pressure the iteration stopped at, so that
 *   the states returned belong to that pressure and not to the trial
 *   pressure before it;
 * - that fan is the root only if it is admissible and its residual is below
 *   `root_residual_tolerance`; otherwise the pressure is the next trial
 *   pressure and the iteration goes on, within the limits above.
 *
 * An iteration that fails at its first trial pressure, or at the evaluation
 * after a stop there, is repeated once with `retry_trial_factor` in place of
 * `first_trial_factor`. `hlld_flux` also requires
 * `fast_wave_states_are_physical` of the root.
 *
 * `evaluations` is increased by the number of fans evaluated.
 */
std::optional<Fan> find_root(gsl::not_null<size_t*> evaluations,
                             const JumpVector& left_jump,
                             const JumpVector& right_jump, double left_speed,
                             double right_speed, double normal_magnetic_field,
                             double seed);

/*!
 * \brief Whether the states behind the two fast waves are subluminal and
 * have a positive density and a positive gas pressure
 * \f$p - b^2 / 2\f$.
 */
bool fast_wave_states_are_physical(const Fan& fan, const JumpVector& left_jump,
                                   const JumpVector& right_jump,
                                   double left_speed, double right_speed,
                                   double normal_magnetic_field);

/*!
 * \brief The state vector behind a fast wave, Eqs. (32) to (34) of
 * \cite Mignone2009 with \f$\tau = E - D\f$.
 */
SpecialRelativisticMhd_detail::StateVector fast_wave_state_vector(
    const FastWaveState& state, const JumpVector& jump, double speed,
    double normal_magnetic_field, double total_pressure);

/*!
 * \brief The state vector between a rotational wave and the contact wave,
 * Eqs. (50) to (52) of \cite Mignone2009 with \f$\tau = E - D\f$.
 *
 * The field is `contact_field` divided by `rotational_speed_difference`. The
 * velocity is the mean of the two sides' velocities from Eq. (47), in all
 * three components. `fast_wave_vector` is the state vector behind the fast
 * wave of the side `side`.
 */
SpecialRelativisticMhd_detail::StateVector contact_state_vector(
    const Fan& fan,
    const SpecialRelativisticMhd_detail::StateVector& fast_wave_vector,
    double normal_magnetic_field, Side side);

/*!
 * \brief The flux \f$F - w U\f$ of the fan on the ray of speed `ray_speed`.
 *
 * The ray must lie between the two fast waves. The region is the one behind
 * the left fast wave if
 * \f$K^n_L \geq w - \varepsilon\f$, the one behind the right fast wave if
 * \f$K^n_R \leq w + \varepsilon\f$ (\f$\varepsilon\f$ = `wave_order_slack`),
 * and otherwise the one on the left of the contact wave if the contact speed
 * exceeds \f$w\f$ and the one on its right if not. The flux of a region
 * follows from the input state of its side by the jump conditions across
 * the waves between them, Eq. (11) of \cite Mignone2009.
 */
SpecialRelativisticMhd_detail::StateVector sample_fan(
    const Fan& fan,
    const SpecialRelativisticMhd_detail::StateVector& left_state,
    const SpecialRelativisticMhd_detail::StateVector& left_flux,
    const SpecialRelativisticMhd_detail::StateVector& right_state,
    const SpecialRelativisticMhd_detail::StateVector& right_flux,
    double left_speed, double right_speed, double normal_magnetic_field,
    double ray_speed);

/// What `hlld_flux` returned at a face.
enum class Outcome {
  /// The ray lies outside the fan: the flux of the upwind input state.
  Supersonic,
  /// No admissible fan was found: the flux of the HLL fan.
  Hll,
  /// The flux of the five-wave fan, the seed from the quadratic.
  FanFromQuadraticSeed,
  /// The flux of the five-wave fan, the seed from the HLL state.
  FiveWave
};

/*!
 * \brief The outcome of `hlld_flux`, the number of fans it evaluated, and
 * the residual of the fan it accepted.
 *
 * The residual is the difference of the two normal contact velocities,
 * `Fan::residual`, at the pressure the flux was computed with: below
 * `root_residual_tolerance` (or `seed_residual_tolerance` for a seed that is
 * the root). It is zero where the flux is not that of the five-wave fan.
 */
struct Result {
  Outcome outcome;
  size_t evaluations;
  double residual;
};

/*!
 * \brief The HLLD flux \f$F - w U\f$ through a face that moves with the
 * speed `ray_speed`.
 *
 * The outer speeds are the smaller of the two states' left-going bounds of
 * the fast speed and the larger of their right-going ones
 * (`SpecialRelativisticMhd_detail::fast_speed_bounds`, combined as in the
 * estimate of \cite Davis1988); if either state has none they are
 * \f$\mp 1\f$. They are bounds, not the fast speeds themselves: where the
 * field lies along the normal and the Alfv&eacute;n speed exceeds the sound
 * speed, a fast wave and the rotational wave behind it coincide, the region
 * between them closes, and whether a fan is found would depend on the last
 * bits of the inputs. The bounds keep the outer waves apart from the
 * rotational waves there. A ray outside the outer speeds takes the flux of
 * the upwind state.
 * `adiabatic_index` is used only for the seed of the iteration
 * (`seed_pressure`). Where the seed, the iteration (`find_root`) or
 * `fast_wave_states_are_physical` fails, the flux is that of the HLL fan
 * between the outer speeds, on the same ray.
 *
 * Nothing is thrown and nothing is allocated. Trial states can divide by
 * zero or take the square root of a negative number; the function relies on
 * the results propagating as values that are not numbers, so floating-point
 * exceptions must not trap while it runs.
 */
Result hlld_flux(
    gsl::not_null<SpecialRelativisticMhd_detail::StateVector*> flux,
    const SpecialRelativisticMhd_detail::PrimitiveState& left,
    const SpecialRelativisticMhd_detail::PrimitiveState& right,
    double normal_magnetic_field, double adiabatic_index, double ray_speed);

/*!
 * \brief `hlld_flux` with the outer speeds (left, right) given.
 *
 * Everything else is as in `hlld_flux`. Any outer speeds that bound the fan
 * give the five-wave fan of the two states between them, e.g. the fast
 * speeds themselves, the first and the last of
 * `SpecialRelativisticMhd_detail::magnetosonic_speeds`.
 */
Result hlld_flux(
    gsl::not_null<SpecialRelativisticMhd_detail::StateVector*> flux,
    const SpecialRelativisticMhd_detail::PrimitiveState& left,
    const SpecialRelativisticMhd_detail::PrimitiveState& right,
    double normal_magnetic_field, double adiabatic_index, double ray_speed,
    const std::array<double, 2>& outer_speeds);
}  // namespace grmhd::ValenciaDivClean::BoundaryCorrections::HlldKernel_detail
