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
 * \brief HLLx, the HLLD Riemann solver of \cite Mignone2009 with the two slow
 * magnetosonic fronts restored, as functions of two states in an orthonormal
 * frame.
 *
 * The fan has seven waves: on each side a fast front, a rotational front and
 * a slow front, and the contact between them. It is the five-wave fan of
 * `grmhd::ValenciaDivClean::BoundaryCorrections::HlldKernel_detail` with a
 * slow front between each rotational wave and the contact, the construction
 * that \cite Zhang2026 give for Newtonian MHD, written here in the
 * relativistic variables. The fast fronts keep the outer speeds
 * of the HLLD fan and the speeds of the slow fronts are estimates; the rest
 * of the fan follows from the jump conditions.
 *
 * The unknowns are the total pressure behind each fast front, \f$p_{fL}\f$
 * and \f$p_{fR}\f$, the total pressure at the contact, \f$p_m\f$, and the
 * transverse field behind each rotational front:
 *
 * \f{align*}{
 *   z = (p_{fL}, p_{fR}, p_m, B^{t_1}_{aL}, B^{t_2}_{aL}, B^{t_1}_{aR},
 *        B^{t_2}_{aR}).
 * \f}
 *
 * The state behind each fast front follows from the jump conditions at its
 * total pressure, Eqs. (23) to (31) of \cite Mignone2009 (`jump_map`). The
 * rotational front of each side carries the vector \f$K\f$ of Eq. (43) of
 * that state unchanged, and its speed is \f$K^n\f$; the velocity behind it
 * is that of Eq. (47) with the trial field (`rotational_velocity`), and the
 * density follows from the conservation of mass. Each slow front is a jump of
 * the same kind as a fast front, to the total pressure \f$p_m\f$. The seven
 * residuals are the jumps of the three velocity components and of the two
 * transverse field components across the contact, and the equation of state
 * of the two states at the contact (`closure_residual`), an ideal gas with
 * the face's adiabatic index. They are solved by a damped Newton iteration
 * from the HLLD fan (`newton`), and the flux of the converged fan follows
 * from the jump conditions across the waves between the ray and the input
 * state of its side (`sample_fan`). A fan is returned only where it is
 * admissible (`is_admissible`) and its states are physical
 * (`states_are_physical`): each of its six states has finite values, a speed
 * below that of light, a positive density, \f$w_T > p_T\f$, a positive gas
 * pressure \f$p_T - b^2 / 2\f$ and a positive enthalpy density
 * \f$w_T - b^2\f$, and its waves are in order.
 *
 * Where the magnetic field is along the normal on both sides, the fast and
 * the rotational waves coincide and the construction degenerates. There the
 * longitudinal part of the system is relativistic hydrodynamics, and the
 * flux is the relativistic HLLC flux of Mignone and Bodo (2005) between the
 * slow (acoustic) speeds, with a star relation that carries a small
 * transverse field and velocity (`field_aligned_flux`). `hllx_flux` strings
 * all of this together with the HLLD solver.
 *
 * The functions take the speed \f$w\f$ of the ray on which the fan is sampled
 * and return \f$F - w U\f$ of the region that contains it, as the HLLD kernel
 * does.
 *
 * Within the seven-wave fan the state vectors and fluxes are those of
 * `SpecialRelativisticMhd_detail::StateVector` with the energy \f$E = \tau +
 * D\f$ in place of \f$\tau\f$, as in the paper.
 */
namespace grmhd::ValenciaDivClean::BoundaryCorrections::HllxKernel_detail {
/// The iteration stops when the norm of the scaled residual is below this.
inline constexpr double newton_tolerance = 1.0e-10;
/// The iteration gives up after this many steps.
inline constexpr size_t max_newton_steps = 60;
/// The step of the forward differences of the Jacobian, relative to the
/// scale of each unknown.
inline constexpr double jacobian_step = 1.0e-7;
/// A step is accepted where the norm of the scaled residual has decreased by
/// at least this factor times the step length.
inline constexpr double sufficient_decrease = 1.0e-4;
/// The number of times a Newton step is halved before the
/// Levenberg-Marquardt steps are tried.
inline constexpr size_t newton_halvings = 12;
/// The damping of the Levenberg-Marquardt steps, relative to the squared
/// Frobenius norm of the Jacobian, tried in this order.
inline constexpr std::array<double, 5> levenberg_marquardt_damping{
    {1.0e-6, 1.0e-4, 1.0e-2, 1.0, 1.0e2}};
/// The number of times a Levenberg-Marquardt step is halved.
inline constexpr size_t levenberg_marquardt_halvings = 8;
/// A pivot of the linear solve smaller than this in magnitude makes the
/// matrix singular.
inline constexpr double smallest_pivot = 1.0e-300;
/// The number of steps of the continuation in the slow speeds.
inline constexpr size_t continuation_steps = 4;
/// Each slow speed is kept this fraction of its interval between the
/// rotational speed and the contact speed of the HLLD fan away from both
/// ends.
inline constexpr double slow_speed_margin = 0.05;
/// The rows of the two closure residuals are scaled by at least this
/// fraction of the total enthalpy density at the contact.
inline constexpr double closure_scale_floor = 1.0e-5;
/// The relative slack of the order of a fast and a rotational front, which
/// coincide to round-off where the transverse field vanishes.
inline constexpr double fast_rotational_order_slack = 1.0e-12;
/// A face takes the field-aligned branch where the transverse field of both
/// sides is at most this fraction of the normal field and the test of
/// `field_aligned_pressure_tolerance` holds.
inline constexpr double field_aligned_tolerance = 1.0e-2;
/// The second test of the field-aligned branch: both \f$|B^t|^2 / 2\f$ and
/// \f$(B^n)^2 |v^t|^2 / 2\f$ are at most this fraction of the side's pressure.
inline constexpr double field_aligned_pressure_tolerance = 1.0e-2;
/// Where the five-wave or the seven-wave stage fails, a face takes the
/// field-aligned branch with this tolerance of the transverse field in place
/// of `field_aligned_tolerance`, and with
/// `fallback_field_aligned_pressure_tolerance`.
inline constexpr double fallback_field_aligned_tolerance = 5.0e-2;
/// The tolerance of the pressure in the field-aligned branch's test where the
/// five-wave or the seven-wave stage fails, in place of
/// `field_aligned_pressure_tolerance`.
inline constexpr double fallback_field_aligned_pressure_tolerance = 1.0e-3;

/*!
 * \brief The state of a region of the seven-wave fan,
 * \f$(D, v^n, v^{t_1}, v^{t_2}, B^{t_1}, B^{t_2}, w_T, p_T)\f$, with the
 * total enthalpy density \f$w_T = \rho h + b^2\f$ and the total pressure
 * \f$p_T = p + b^2 / 2\f$.
 */
using AuxiliaryState = std::array<double, 8>;

/// The seven unknowns \f$z\f$ of the seven-wave fan.
using Unknowns = std::array<double, 7>;

/// The state vector of an auxiliary state, with the energy \f$E\f$.
SpecialRelativisticMhd_detail::StateVector auxiliary_state_vector(
    const AuxiliaryState& state, double normal_magnetic_field);

/// The flux of an auxiliary state, with the energy \f$E\f$ and the total
/// pressure in the normal momentum flux.
SpecialRelativisticMhd_detail::StateVector auxiliary_flux(
    const AuxiliaryState& state, double normal_magnetic_field);

/*!
 * \brief The state behind a front of speed `speed` from the vector
 * \f$R = \lambda U - F\f$ of the state ahead of it (with the energy \f$E\f$)
 * and the total pressure behind it, Eqs. (23) to (31) of \cite Mignone2009.
 */
AuxiliaryState jump_map(const SpecialRelativisticMhd_detail::StateVector& jump,
                        double speed, double normal_magnetic_field,
                        double total_pressure);

/// The vector \f$K\f$ of Eq. (43) of \cite Mignone2009 for the state behind
/// a fast front, with \f$\eta = \pm\sqrt{w_T}\f$.
std::array<double, 3> k_vector(const AuxiliaryState& state,
                               double normal_magnetic_field, double eta);

/// The velocity behind a rotational front, Eq. (47) of \cite Mignone2009,
/// from its vector \f$K\f$, \f$\eta\f$ and the transverse field behind it.
std::array<double, 3> rotational_velocity(
    const std::array<double, 3>& k, double eta,
    const std::array<double, 2>& transverse_magnetic_field,
    double normal_magnetic_field);

/*!
 * \brief The equation of state of an auxiliary state,
 *
 * \f{align*}{
 *   w_T - b^2 - D \sqrt{1 - v^2}
 *   - \frac{\Gamma}{\Gamma - 1} \left(p_T - \frac{b^2}{2}\right),
 * \f}
 *
 * which vanishes for an ideal gas with the adiabatic index \f$\Gamma\f$.
 */
double closure_residual(const AuxiliaryState& state,
                        double normal_magnetic_field, double adiabatic_index);

/*!
 * \brief What the seven-wave fan is built from: the two input states and
 * their fluxes (with the energy \f$E\f$), the vectors
 * \f$R = \lambda U - F\f$ for the fast speeds, the four outer speeds, the
 * normal field, the adiabatic index of the closure and the ray.
 */
struct Context {
  SpecialRelativisticMhd_detail::StateVector left_state;
  SpecialRelativisticMhd_detail::StateVector right_state;
  SpecialRelativisticMhd_detail::StateVector left_flux;
  SpecialRelativisticMhd_detail::StateVector right_flux;
  SpecialRelativisticMhd_detail::StateVector left_jump;
  SpecialRelativisticMhd_detail::StateVector right_jump;
  double left_fast_speed;
  double right_fast_speed;
  double left_slow_speed;
  double right_slow_speed;
  double normal_magnetic_field;
  double adiabatic_index;
  double ray_speed;
};

/*!
 * \brief The seven-wave fan at the unknowns \f$z\f$: the states behind the
 * fast, rotational and slow fronts of each side (from left to right), the
 * speeds of the rotational fronts and of the contact, and the residuals.
 *
 * The contact speed is the mean of the normal velocities on its two sides.
 * The other members are kept so that `residual_column` can evaluate the fan
 * with one unknown changed without the parts that do not depend on it.
 */
struct SevenWaveFan {
  AuxiliaryState left_fast;
  AuxiliaryState left_rotational;
  AuxiliaryState left_slow;
  AuxiliaryState right_slow;
  AuxiliaryState right_rotational;
  AuxiliaryState right_fast;
  double left_rotational_speed;
  double right_rotational_speed;
  double contact_speed;
  std::array<double, 7> residual;
  double left_eta;
  double right_eta;
  std::array<double, 3> left_k;
  std::array<double, 3> right_k;
  SpecialRelativisticMhd_detail::StateVector left_slow_jump;
  SpecialRelativisticMhd_detail::StateVector right_slow_jump;
};

/// The fan at the unknowns `z`.
SevenWaveFan evaluate_fan(const Unknowns& z, const Context& context);

/*!
 * \brief The residuals of the fan at `z` with the unknown `k` replaced by
 * `z_k`, where `fan` is the fan at `z`.
 *
 * Only the part of the fan that the unknown feeds is evaluated again, by the
 * functions that `evaluate_fan` uses, so the result is the residual of
 * `evaluate_fan` at the changed unknowns, bit for bit.
 */
std::array<double, 7> residual_column(const Context& context, const Unknowns& z,
                                      const SevenWaveFan& fan, size_t k,
                                      double z_k);

/*!
 * \brief Whether a fan is admissible: finite unknowns; in each of the six
 * states, finite values, a speed below that of light, a positive density and
 * \f$w_T > p_T\f$; and the order of the waves,
 *
 * \f{align*}{
 *   \lambda_{fL} \lesssim \lambda_{aL} < \lambda_{sL} < \lambda_m
 *   < \lambda_{sR} < \lambda_{aR} \lesssim \lambda_{fR},
 * \f}
 *
 * where \f$\lesssim\f$ allows the slack `fast_rotational_order_slack`.
 */
bool is_admissible(const SevenWaveFan& fan, const Context& context,
                   const Unknowns& z);

/*!
 * \brief Whether each of the six states of a fan has a positive gas pressure
 * \f$p_T - b^2 / 2\f$ and a positive enthalpy density \f$w_T - b^2\f$.
 *
 * `solve_seven_wave_fan` returns no fan that fails this test. It is not part
 * of `is_admissible`, which the seed and every step of the iteration must
 * pass: the seed is the HLLD fan, whose states next to the contact are not
 * tested for a positive gas pressure, and an iterate can fail it on the way
 * to a root that passes.
 */
bool states_are_physical(const SevenWaveFan& fan, double normal_magnetic_field);

/*!
 * \brief The scales of the residuals (`row`) and of the unknowns (`column`)
 * from the seed, and the fan at the seed.
 *
 * The velocity rows are scaled by the width of the fan,
 * \f$\lambda_{fR} - \lambda_{fL}\f$, the field rows and columns by the
 * largest of the seed's transverse fields, \f$|B^n|\f$ and
 * \f$\sqrt{p^*}\f$, the pressure columns by the seed's pressure \f$p^*\f$,
 * and the closure rows by the larger of \f$p^*\f$ and
 * `closure_scale_floor` times the total enthalpy density at the contact.
 * The scales do not change under a change of units.
 */
void scales(gsl::not_null<std::array<double, 7>*> row,
            gsl::not_null<std::array<double, 7>*> column,
            gsl::not_null<SevenWaveFan*> fan, const Context& context,
            const Unknowns& seed);

/*!
 * \brief A damped Newton iteration on the scaled residuals, from `z` with its
 * fan `fan`; returns whether the norm of the scaled residual reached
 * `newton_tolerance` at an admissible fan.
 *
 * The Jacobian is taken by forward differences with the step `jacobian_step`
 * times the scale of each unknown (`residual_column`). A Newton step is
 * halved up to `newton_halvings` times until the fan is admissible and the
 * norm has decreased by the factor \f$1 - c \lambda\f$ for a step of length
 * \f$\lambda\f$, with \f$c\f$ = `sufficient_decrease`. If none is accepted,
 * Levenberg-Marquardt steps with the damping `levenberg_marquardt_damping` are
 * tried, each halved up to `levenberg_marquardt_halvings` times. The iteration
 * gives up when no step is accepted, or after `max_newton_steps` steps.
 *
 * On return `z` is the last accepted point and `fan` the fan there.
 * `steps` is set to the number of steps taken.
 */
bool newton(gsl::not_null<Unknowns*> z, gsl::not_null<SevenWaveFan*> fan,
            gsl::not_null<size_t*> steps, const Context& context,
            const std::array<double, 7>& row,
            const std::array<double, 7>& column);

/// Clamp each slow speed into the middle of its interval between the
/// rotational speed and the contact speed, `slow_speed_margin` of its width
/// away from both ends.
void clamp_slow_speeds(gsl::not_null<double*> left_slow_speed,
                       gsl::not_null<double*> right_slow_speed,
                       double left_rotational_speed, double contact_speed,
                       double right_rotational_speed);

/*!
 * \brief The flux \f$F - w U\f$ of a fan on the ray of the context, with the
 * energy \f$E\f$.
 *
 * The flux of each region follows from the input state of its side by the
 * jump conditions across the waves between them. The region is chosen by
 * comparing the speeds of the waves with the ray from the outside in.
 */
SpecialRelativisticMhd_detail::StateVector sample_fan(const SevenWaveFan& fan,
                                                      const Context& context);

/// What `solve_seven_wave_fan` found.
enum class SevenWaveOutcome {
  /// The fan at the slow speeds of the context.
  Converged,
  /// The fan at slow speeds part of the way from the middles of their
  /// intervals to those of the context.
  Partial,
  /// No fan.
  Failed
};

/*!
 * \brief The seven-wave fan from the seed `seed` and its flux (with the
 * energy \f$E\f$) on the ray.
 *
 * The scales are taken at the seed and `newton` runs from it. If it fails,
 * the slow speeds are moved from the middles of their intervals,
 * \f$(\lambda_a + \lambda_c) / 2\f$, to those of the context in
 * `continuation_steps` equal steps, each solved by `newton` from the root of
 * the step before; the last root found is kept. A fan whose states are not
 * physical (`states_are_physical`) is not returned: the outcome is then
 * `Failed`. `flux` is set unless the outcome is `Failed`. `steps` is
 * increased by the number of Newton steps taken.
 */
SevenWaveOutcome solve_seven_wave_fan(
    gsl::not_null<SpecialRelativisticMhd_detail::StateVector*> flux,
    gsl::not_null<size_t*> steps, const Context& context, const Unknowns& seed,
    double left_rotational_speed, double contact_speed,
    double right_rotational_speed);

/*!
 * \brief Whether a face takes the field-aligned branch.
 *
 * It does where on both sides
 *
 * \f{align*}{
 *   |B^t| &\leq \epsilon |B^n|, &
 *   \frac{|B^t|^2}{2} &\leq \epsilon_p p, &
 *   \frac{(B^n)^2 |v^t|^2}{2} &\leq \epsilon_p p, &
 *   \frac{(B^n)^2}{\rho h + (B^n)^2} &> c_s^2,
 * \f}
 *
 * with \f$B^n \neq 0\f$. The last condition makes the fast and the
 * rotational waves coincide. The others bound the waves that
 * `field_aligned_flux` does not resolve. It gives \f$D\f$, \f$S_n\f$ and
 * \f$E\f$ a fan of the two acoustic waves and the contact, and the transverse
 * components the HLL flux between the outer speeds, so the rotational waves,
 * across which \f$B^t\f$ and \f$v^t\f$ turn, are spread over the whole fan.
 * So is the jump of the transverse momentum at a contact, where the density
 * changes and \f$v^t\f$ and \f$B^t\f$ do not: the transverse components take
 * the HLL flux there too. Identical states get their own flux on every ray,
 * and an isolated contact its own \f$D\f$, \f$S_n\f$ and \f$E\f$, whatever
 * \f$B^t\f$ and \f$v^t\f$.
 */
bool takes_field_aligned_branch(
    const SpecialRelativisticMhd_detail::PrimitiveState& left,
    const SpecialRelativisticMhd_detail::PrimitiveState& right,
    double normal_magnetic_field, double tolerance, double pressure_tolerance);

/*!
 * \brief The flux \f$F - w U\f$ of the field-aligned branch, or nothing where
 * its contact speed is not between its acoustic speeds.
 *
 * The variables \f$q = (D, S_n, E')\f$, with \f$E' = E - (B^n)^2 / 2\f$ and
 * the normal momentum flux \f$F_{S_n} = F(S_n) + (B^n)^2 / 2\f$, take a fan of
 * three waves: the acoustic waves at
 * \f$\lambda_{sL} = \min_{L,R} (v^n - c_s) / (1 - v^n c_s)\f$ and
 * \f$\lambda_{sR} = \max_{L,R} (v^n + c_s) / (1 + v^n c_s)\f$, and the contact
 * at \f$\lambda_*\f$. A state has \f$F(D) = D v^n\f$ and \f$F(E) = S_n\f$,
 * and with \f$p' = F_{S_n} - S_n v^n\f$
 *
 * \f{align*}{
 *   S_n &= (E' + p') v^n - \Delta, &
 *   \Delta &= (B^n)^2 v^n |v^t|^2 + B^n (1 - (v^n)^2) v^t \cdot B^t
 *   = (v^n B^t - F(B^t)) \cdot (B^t - v^n F(B^t)),
 * \f}
 *
 * which is the relation of relativistic hydrodynamics where \f$v^t = 0\f$. A
 * star region obeys the same with \f$v^n = \lambda_*\f$, its pressure
 * \f$p_*\f$ and \f$\Delta = \Delta_*\f$. One \f$\Delta_*\f$ serves both star
 * regions: \f$\Delta\f$ depends only on the velocity and the field, which are
 * continuous across the contact, and a value of its own on each side would
 * break the jump condition of the energy there. It is the \f$\Delta\f$ of a
 * state with the normal velocity \f$\lambda\f$, the transverse field
 * \f$\bar{B}\f$ and its flux \f$\bar{F}\f$, the HLL state and flux of
 * \f$B^t\f$ between the outer speeds `left_speed` and `right_speed`:
 *
 * \f{align*}{
 *   \Delta_*(\lambda) = (\lambda \bar{B} - \bar{F}) \cdot
 *   (\bar{B} - \lambda \bar{F}) = c_0 + c_1 \lambda + c_0 \lambda^2,
 * \f}
 *
 * with \f$c_0 = -\bar{F} \cdot \bar{B}\f$ and
 * \f$c_1 = |\bar{B}|^2 + |\bar{F}|^2\f$, at \f$\lambda = \lambda_*\f$. With
 * \f$R = \lambda_s q - F(q)\f$ of the side of the acoustic speed
 * \f$\lambda_s\f$, the jump conditions across it give
 *
 * \f{align*}{
 *   D_* &= \frac{R_D}{\lambda_s - \lambda_*}, &
 *   S_{n*} &= \frac{R_{S_n} + p_*}{\lambda_s - \lambda_*}, \\
 *   E'_* &= \frac{R_E + p_* \lambda_* - \Delta_*}{\lambda_s - \lambda_*}, &
 *   p_{*s} &= \frac{R_{S_n} - R_E \lambda_* + \lambda_s \Delta_*}
 *   {\lambda_s \lambda_* - 1},
 * \f}
 *
 * and the two sides' \f$p_{*s}\f$ agree where \f$\lambda_*\f$ is a root of
 *
 * \f{align*}{
 *   (F_E^\mathrm{hll} + c_0) \lambda^2
 *   - (E'^\mathrm{hll} + F_{S_n}^\mathrm{hll} - c_1) \lambda
 *   + S_n^\mathrm{hll} + c_0 = 0,
 * \f}
 *
 * with the HLL state and flux of \f$q\f$ between the acoustic speeds. The
 * contact speed is its root inside the light cone, written as
 * \f$\lambda_* = 2 m / (\beta + \sqrt{\beta^2 - 4 \alpha m})\f$ with
 * \f$\alpha = F_E^\mathrm{hll} + c_0\f$,
 * \f$\beta = E'^\mathrm{hll} + F_{S_n}^\mathrm{hll} - c_1\f$ and
 * \f$m = S_n^\mathrm{hll} + c_0\f$, so that it does not cancel where
 * \f$\alpha\f$ is small. The pressure at the contact is the mean of the
 * values its two sides give. The fan conserves \f$D\f$, \f$S_n\f$ and
 * \f$E\f$, identical states get their own flux on every ray, and an isolated
 * contact its own \f$D\f$, \f$S_n\f$ and \f$E\f$. Where \f$B^t = v^t = 0\f$
 * on both sides, \f$\bar{B} = \bar{F} = 0\f$ and this is the relativistic
 * HLLC flux of Mignone and Bodo (2005).
 *
 * Where the quadratic has no real root, or its root is not finite or not
 * strictly between \f$\lambda_{sL}\f$ and \f$\lambda_{sR}\f$, nothing is
 * returned: the star states would not be physical, and a ray of the fan
 * could take the wrong one. The check does not depend on the ray.
 *
 * The other components take the HLL flux between the outer speeds. The
 * states and fluxes are those of `SpecialRelativisticMhd_detail::StateVector`,
 * with \f$\tau\f$.
 */
std::optional<SpecialRelativisticMhd_detail::StateVector> field_aligned_flux(
    const SpecialRelativisticMhd_detail::PrimitiveState& left,
    const SpecialRelativisticMhd_detail::PrimitiveState& right,
    const SpecialRelativisticMhd_detail::StateVector& left_state,
    const SpecialRelativisticMhd_detail::StateVector& left_flux,
    const SpecialRelativisticMhd_detail::StateVector& right_state,
    const SpecialRelativisticMhd_detail::StateVector& right_flux,
    double left_speed, double right_speed, double normal_magnetic_field,
    double ray_speed);

/// What `hllx_flux` returned at a face.
enum class Outcome {
  /// The ray lies outside the fan: the flux of the upwind input state.
  Supersonic,
  /// No admissible HLLD fan: the flux of the HLL fan.
  Hll,
  /// The flux of the HLLD fan, its seed from the quadratic of the
  /// \f$B^n \to 0\f$ limit (the seven-wave stage is not tried).
  FanFromQuadraticSeed,
  /// The flux of the seven-wave fan.
  SevenWave,
  /// The flux of the seven-wave fan at slow speeds short of the estimates.
  SevenWavePartial,
  /// The flux of the HLLD fan: the seven-wave stage failed.
  FiveWave,
  /// The flux of the field-aligned branch.
  FieldAligned,
  /// The flux of the field-aligned branch where the HLLD fan or the
  /// seven-wave fan failed.
  FieldAlignedFallback
};

/// The outcome of `hllx_flux` and the number of Newton steps it took.
struct Result {
  Outcome outcome;
  size_t newton_steps;
};

/*!
 * \brief The HLLx flux \f$F - w U\f$ through a face that moves with the
 * speed `ray_speed`.
 *
 * - The outer speeds, the flux of a ray outside them and the HLL fan are
 *   those of `HlldKernel_detail::hlld_flux`.
 * - A face that `takes_field_aligned_branch` with `field_aligned_tolerance`
 *   and `field_aligned_pressure_tolerance` takes `field_aligned_flux`.
 * - Otherwise the HLLD fan is found as `HlldKernel_detail::hlld_flux` finds it.
 * Where there is none, a face that takes the field-aligned branch with the
 *   fallback tolerances takes `field_aligned_flux`, and any other the HLL
 *   flux. Where the seed came from the quadratic, the flux is the HLLD fan's.
 * - Otherwise the slow speeds are the means of the two states' slow
 *   magnetosonic speeds (`SpecialRelativisticMhd_detail::magnetosonic_speeds`),
 * clamped by `clamp_slow_speeds`, and the seven-wave fan is solved from the
 * seed \f$z = (p, p, p, B^t_c, B^t_c)\f$ of the HLLD fan's total pressure and
 *   the field at its contact (`solve_seven_wave_fan`). Where it fails, a face
 *   that takes the field-aligned branch with the fallback tolerances takes
 *   `field_aligned_flux`, and any other the flux of the HLLD fan, which is
 *   also the flux where a state has no slow speeds.
 *
 * A face whose contact speed fails the check of `field_aligned_flux` does not
 * take the branch at any of the three: it goes on as a face outside the
 * gates, to the HLLD fan, to the HLL flux where there is no HLLD fan, and to
 * the HLLD fan's flux where the seven-wave fan failed.
 *
 * `adiabatic_index` is that of the seed of the HLLD fan and of the closure
 * of the seven-wave fan. Nothing is thrown and nothing is allocated; as for
 * `HlldKernel_detail::hlld_flux`, floating-point exceptions must not trap while
 * it runs.
 */
Result hllx_flux(
    gsl::not_null<SpecialRelativisticMhd_detail::StateVector*> flux,
    const SpecialRelativisticMhd_detail::PrimitiveState& left,
    const SpecialRelativisticMhd_detail::PrimitiveState& right,
    double normal_magnetic_field, double adiabatic_index, double ray_speed);
}  // namespace grmhd::ValenciaDivClean::BoundaryCorrections::HllxKernel_detail
