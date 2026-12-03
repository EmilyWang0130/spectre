// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/HlldKernel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>

#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/SpecialRelativisticMhd.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"

namespace grmhd::ValenciaDivClean::BoundaryCorrections::HlldKernel_detail {
namespace {
namespace srmhd = SpecialRelativisticMhd_detail;

// The three components of the field between the rotational waves, and the
// velocity there on the side of `state`, Eq. (47) of the paper.
std::array<double, 3> contact_velocity(const FastWaveState& state,
                                       const std::array<double, 3>& field) {
  const auto& k = state.k;
  const double k_squared = square(k[0]) + square(k[1]) + square(k[2]);
  const double k_dot_field =
      k[0] * field[0] + k[1] * field[1] + k[2] * field[2];
  const double factor = (1.0 - k_squared) / (state.eta - k_dot_field);
  return {{k[0] - field[0] * factor, k[1] - field[1] * factor,
           k[2] - field[2] * factor}};
}
}  // namespace

JumpVector jump_vector(const srmhd::StateVector& state,
                       const srmhd::StateVector& flux, const double speed) {
  JumpVector result{};
  result.density =
      speed * state[srmhd::density_index] - flux[srmhd::density_index];
  for (size_t k = 0; k < 3; ++k) {
    gsl::at(result.momentum, k) =
        speed * gsl::at(state, srmhd::normal_momentum_index + k) -
        gsl::at(flux, srmhd::normal_momentum_index + k);
  }
  // E = tau + D and F_E = F_tau + F_D
  result.energy = speed * state[srmhd::energy_index] -
                  flux[srmhd::energy_index] + result.density;
  for (size_t k = 0; k < 2; ++k) {
    gsl::at(result.transverse_magnetic_field, k) =
        speed * gsl::at(state, srmhd::first_transverse_field_index + k) -
        gsl::at(flux, srmhd::first_transverse_field_index + k);
  }
  return result;
}

bool fast_wave_state(const gsl::not_null<FastWaveState*> result,
                     const JumpVector& jump, const double speed,
                     const double normal_magnetic_field,
                     const double total_pressure, const Side side) {
  const auto& r_m = jump.momentum;
  const auto& r_b = jump.transverse_magnetic_field;
  const double one_minus_speed_squared = 1.0 - square(speed);
  const double a =
      r_m[0] - speed * jump.energy + total_pressure * one_minus_speed_squared;
  const double g = square(r_b[0]) + square(r_b[1]);
  const double c = r_m[1] * r_b[0] + r_m[2] * r_b[1];
  const double q =
      -a - g + square(normal_magnetic_field) * one_minus_speed_squared;
  const double energy_term = speed * total_pressure + jump.energy;
  const double x =
      normal_magnetic_field * (a * speed * normal_magnetic_field + c) -
      (a + g) * energy_term;
  const double transverse_term =
      c + normal_magnetic_field * (speed * r_m[0] - jump.energy);
  const std::array<double, 3> velocity{
      {(normal_magnetic_field * (a * normal_magnetic_field + speed * c) -
        (a + g) * (total_pressure + r_m[0])) /
           x,
       (q * r_m[1] + r_b[0] * transverse_term) / x,
       (q * r_m[2] + r_b[1] * transverse_term) / x}};
  result->total_enthalpy_density =
      total_pressure +
      (jump.energy -
       (velocity[0] * r_m[0] + velocity[1] * r_m[1] + velocity[2] * r_m[2])) /
          (speed - velocity[0]);
  if (result->total_enthalpy_density < 0.0) {
    return false;
  }
  result->velocity = velocity;
  result->transverse_magnetic_field = {
      {-(r_b[0] * energy_term - normal_magnetic_field * r_m[1]) / a,
       -(r_b[1] * energy_term - normal_magnetic_field * r_m[2]) / a}};
  result->eta = (side == Side::Left ? -1.0 : 1.0) *
                (normal_magnetic_field > 0.0 ? 1.0 : -1.0) *
                std::sqrt(result->total_enthalpy_density);
  const double denominator = energy_term + normal_magnetic_field * result->eta;
  result->k = {
      {(r_m[0] + total_pressure + speed * normal_magnetic_field * result->eta) /
           denominator,
       (r_m[1] + r_b[0] * result->eta) / denominator,
       (r_m[2] + r_b[1] * result->eta) / denominator}};
  return true;
}

Fan evaluate_fan(const JumpVector& left_jump, const JumpVector& right_jump,
                 const double left_speed, const double right_speed,
                 const double normal_magnetic_field,
                 const double total_pressure) {
  Fan fan{};
  fan.total_pressure = total_pressure;
  fan.residual = std::numeric_limits<double>::quiet_NaN();
  fan.admissible = false;
  const bool left_has_enthalpy =
      fast_wave_state(make_not_null(&fan.left), left_jump, left_speed,
                      normal_magnetic_field, total_pressure, Side::Left);
  const bool right_has_enthalpy =
      fast_wave_state(make_not_null(&fan.right), right_jump, right_speed,
                      normal_magnetic_field, total_pressure, Side::Right);
  if (not(left_has_enthalpy and right_has_enthalpy)) {
    return fan;
  }
  const FastWaveState& left = fan.left;
  const FastWaveState& right = fan.right;
  // One difference of the rotational speeds throughout: in the normal
  // component of the field between them, in the contact velocities and, by
  // the caller, as the divisor of the transverse field. The offset only
  // keeps the divisor away from zero.
  double speed_difference = right.k[0] - left.k[0];
  if (speed_difference == 0.0) {
    speed_difference = rotational_speed_difference_offset;
  }
  fan.rotational_speed_difference = speed_difference;
  fan.contact_field[0] = normal_magnetic_field * speed_difference;
  for (size_t t = 0; t < 2; ++t) {
    gsl::at(fan.contact_field, t + 1) =
        (gsl::at(right.transverse_magnetic_field, t) *
             (right.k[0] - right.velocity[0]) +
         normal_magnetic_field * gsl::at(right.velocity, t + 1)) -
        (gsl::at(left.transverse_magnetic_field, t) *
             (left.k[0] - left.velocity[0]) +
         normal_magnetic_field * gsl::at(left.velocity, t + 1));
  }
  // Eq. (47) for the normal component, with the difference of the speeds
  // multiplied through
  const auto normal_velocity = [&fan, &normal_magnetic_field,
                                &speed_difference](const FastWaveState& state) {
    const auto& k = state.k;
    const double k_squared = square(k[0]) + square(k[1]) + square(k[2]);
    const double k_dot_field = k[0] * fan.contact_field[0] +
                               k[1] * fan.contact_field[1] +
                               k[2] * fan.contact_field[2];
    return k[0] - normal_magnetic_field * (1.0 - k_squared) * speed_difference /
                      (state.eta * speed_difference - k_dot_field);
  };
  const double left_velocity = normal_velocity(left);
  const double right_velocity = normal_velocity(right);
  fan.contact_normal_velocity = {{left_velocity, right_velocity}};
  fan.contact_speed = 0.5 * (left_velocity + right_velocity);
  fan.residual = left_velocity - right_velocity;
  fan.admissible = left_velocity - left.k[0] > -wave_order_slack and
                   right.k[0] - right_velocity > -wave_order_slack and
                   left_speed < left.velocity[0] and
                   right_speed > right.velocity[0] and
                   right.total_enthalpy_density > total_pressure and
                   left.total_enthalpy_density > total_pressure and
                   left.k[0] - left_speed > -wave_order_slack and
                   right_speed - right.k[0] > -wave_order_slack;
  return fan;
}

std::optional<double> seed_pressure(const gsl::not_null<bool*> from_quadratic,
                                    const srmhd::StateVector& hll_state,
                                    const srmhd::StateVector& hll_flux,
                                    const double normal_magnetic_field,
                                    const double left_total_pressure,
                                    const double right_total_pressure,
                                    const double adiabatic_index) {
  *from_quadratic = square(normal_magnetic_field) /
                        std::max(left_total_pressure, right_total_pressure) <
                    quadratic_seed_threshold;
  if (not *from_quadratic) {
    return srmhd::ideal_gas_total_pressure(hll_state, normal_magnetic_field,
                                           adiabatic_index);
  }
  // The energy with the rest mass and its flux
  const double energy =
      hll_state[srmhd::energy_index] + hll_state[srmhd::density_index];
  const double energy_flux =
      hll_flux[srmhd::energy_index] + hll_flux[srmhd::density_index];
  const double momentum_flux = hll_flux[srmhd::normal_momentum_index];
  const double linear = energy - momentum_flux;
  const double constant =
      hll_state[srmhd::normal_momentum_index] * energy_flux -
      momentum_flux * energy;
  const double discriminant = square(linear) - 4.0 * constant;
  if (not(discriminant >= 0.0)) {
    return std::nullopt;
  }
  return 0.5 * (-linear + std::sqrt(discriminant));
}

std::optional<Fan> find_root(const gsl::not_null<size_t*> evaluations,
                             const JumpVector& left_jump,
                             const JumpVector& right_jump,
                             const double left_speed, const double right_speed,
                             const double normal_magnetic_field,
                             const double seed) {
  const Fan at_seed = evaluate_fan(left_jump, right_jump, left_speed,
                                   right_speed, normal_magnetic_field, seed);
  ++*evaluations;
  if (std::isnan(at_seed.residual) or not at_seed.admissible) {
    return std::nullopt;
  }
  if (std::abs(at_seed.residual) < seed_residual_tolerance) {
    return at_seed;
  }
  for (const double first_factor : {first_trial_factor, retry_trial_factor}) {
    double previous_pressure = seed;
    double previous_residual = at_seed.residual;
    double pressure = first_factor * seed;
    size_t trial = 0;
    // Whether the last step met the rules for a stop, and whether that
    // happened at the first trial pressure.
    bool stopped = false;
    bool stopped_at_first_trial = false;
    while (true) {
      ++trial;
      const Fan fan =
          evaluate_fan(left_jump, right_jump, left_speed, right_speed,
                       normal_magnetic_field, pressure);
      ++*evaluations;
      // The pressure the iteration stopped at is the root if the fan there
      // is admissible and its residual is small; else the iteration goes on
      // from it, within the same limits.
      if (stopped and fan.admissible and
          std::abs(fan.residual) < root_residual_tolerance) {
        return fan;
      }
      if (std::isnan(fan.residual) or not fan.admissible or
          trial > max_trial_pressures or
          (std::abs(fan.residual) > std::abs(previous_residual) and
           trial > trials_before_growth_test)) {
        break;
      }
      const double step = (pressure - previous_pressure) /
                          (fan.residual - previous_residual) * fan.residual;
      previous_pressure = pressure;
      previous_residual = fan.residual;
      pressure -= step;
      if (pressure < 0.0) {
        pressure = negative_pressure_replacement;
      }
      stopped = std::abs(step) < pressure_step_tolerance * pressure or
                std::abs(fan.residual) < residual_tolerance;
      stopped_at_first_trial = stopped and trial == 1;
    }
    // Retried only where the attempt failed at its first trial pressure or
    // at the evaluation after a stop there.
    if (trial != 1 and (trial != 2 or not stopped_at_first_trial)) {
      return std::nullopt;
    }
  }
  return std::nullopt;
}

bool fast_wave_states_are_physical(const Fan& fan, const JumpVector& left_jump,
                                   const JumpVector& right_jump,
                                   const double left_speed,
                                   const double right_speed,
                                   const double normal_magnetic_field) {
  const auto is_physical = [&fan, &normal_magnetic_field](
                               const FastWaveState& state,
                               const JumpVector& jump, const double speed) {
    const auto& v = state.velocity;
    const auto& b_t = state.transverse_magnetic_field;
    const double v_squared = square(v[0]) + square(v[1]) + square(v[2]);
    const double b_squared =
        square(normal_magnetic_field) + square(b_t[0]) + square(b_t[1]);
    const double b_dot_v =
        normal_magnetic_field * v[0] + b_t[0] * v[1] + b_t[1] * v[2];
    const double comoving_b_squared =
        b_squared * (1.0 - v_squared) + square(b_dot_v);
    return v_squared < 1.0 and
           fan.total_pressure - 0.5 * comoving_b_squared > 0.0 and
           jump.density / (speed - v[0]) > 0.0;
  };
  return is_physical(fan.left, left_jump, left_speed) and
         is_physical(fan.right, right_jump, right_speed);
}

srmhd::StateVector fast_wave_state_vector(const FastWaveState& state,
                                          const JumpVector& jump,
                                          const double speed,
                                          const double normal_magnetic_field,
                                          const double total_pressure) {
  const auto& v = state.velocity;
  const double inverse_relative_speed = 1.0 / (speed - v[0]);
  const double density = jump.density * inverse_relative_speed;
  const std::array<double, 3> b{
      {normal_magnetic_field,
       (jump.transverse_magnetic_field[0] - normal_magnetic_field * v[1]) *
           inverse_relative_speed,
       (jump.transverse_magnetic_field[1] - normal_magnetic_field * v[2]) *
           inverse_relative_speed}};
  const double b_dot_v = b[0] * v[0] + b[1] * v[1] + b[2] * v[2];
  const double energy =
      (jump.energy + total_pressure * v[0] - b_dot_v * normal_magnetic_field) *
      inverse_relative_speed;
  return {{density, (energy + total_pressure) * v[0] - b_dot_v * b[0],
           (energy + total_pressure) * v[1] - b_dot_v * b[1],
           (energy + total_pressure) * v[2] - b_dot_v * b[2], energy - density,
           b[1], b[2]}};
}

srmhd::StateVector contact_state_vector(
    const Fan& fan, const srmhd::StateVector& fast_wave_vector,
    const double normal_magnetic_field, const Side side) {
  const std::array<double, 3> b{
      {normal_magnetic_field,
       fan.contact_field[1] / fan.rotational_speed_difference,
       fan.contact_field[2] / fan.rotational_speed_difference}};
  const auto left_velocity = contact_velocity(fan.left, b);
  const auto right_velocity = contact_velocity(fan.right, b);
  const std::array<double, 3> v{{0.5 * (left_velocity[0] + right_velocity[0]),
                                 0.5 * (left_velocity[1] + right_velocity[1]),
                                 0.5 * (left_velocity[2] + right_velocity[2])}};
  const FastWaveState& fast = side == Side::Left ? fan.left : fan.right;
  const double rotational_speed = fast.k[0];
  const double inverse_relative_speed = 1.0 / (rotational_speed - v[0]);
  const double density = fast_wave_vector[srmhd::density_index] *
                         (rotational_speed - fast.velocity[0]) *
                         inverse_relative_speed;
  const double b_dot_v = b[0] * v[0] + b[1] * v[1] + b[2] * v[2];
  const double fast_wave_energy = fast_wave_vector[srmhd::energy_index] +
                                  fast_wave_vector[srmhd::density_index];
  const double energy = (rotational_speed * fast_wave_energy -
                         fast_wave_vector[srmhd::normal_momentum_index] +
                         fan.total_pressure * v[0] - b_dot_v * b[0]) *
                        inverse_relative_speed;
  return {{density, (energy + fan.total_pressure) * v[0] - b_dot_v * b[0],
           (energy + fan.total_pressure) * v[1] - b_dot_v * b[1],
           (energy + fan.total_pressure) * v[2] - b_dot_v * b[2],
           energy - density, b[1], b[2]}};
}

srmhd::StateVector sample_fan(const Fan& fan,
                              const srmhd::StateVector& left_state,
                              const srmhd::StateVector& left_flux,
                              const srmhd::StateVector& right_state,
                              const srmhd::StateVector& right_flux,
                              const double left_speed, const double right_speed,
                              const double normal_magnetic_field,
                              const double ray_speed) {
  Side side = Side::Left;
  bool behind_fast_wave = true;
  if (fan.left.k[0] >= ray_speed - wave_order_slack) {
    side = Side::Left;
  } else if (fan.right.k[0] <= ray_speed + wave_order_slack) {
    side = Side::Right;
  } else {
    behind_fast_wave = false;
    side = fan.contact_speed > ray_speed ? Side::Left : Side::Right;
  }
  const bool is_left = side == Side::Left;
  const srmhd::StateVector& input_state = is_left ? left_state : right_state;
  const srmhd::StateVector& input_flux = is_left ? left_flux : right_flux;
  const double fast_speed = is_left ? left_speed : right_speed;
  const FastWaveState& fast = is_left ? fan.left : fan.right;
  const srmhd::StateVector fast_wave_vector = fast_wave_state_vector(
      fast, jump_vector(input_state, input_flux, fast_speed), fast_speed,
      normal_magnetic_field, fan.total_pressure);
  srmhd::StateVector result{};
  if (behind_fast_wave) {
    for (size_t i = 0; i < srmhd::number_of_components; ++i) {
      gsl::at(result, i) = gsl::at(input_flux, i) +
                           fast_speed * (gsl::at(fast_wave_vector, i) -
                                         gsl::at(input_state, i)) -
                           ray_speed * gsl::at(fast_wave_vector, i);
    }
    return result;
  }
  const srmhd::StateVector contact_vector =
      contact_state_vector(fan, fast_wave_vector, normal_magnetic_field, side);
  const double rotational_speed = fast.k[0];
  for (size_t i = 0; i < srmhd::number_of_components; ++i) {
    gsl::at(result, i) =
        gsl::at(input_flux, i) +
        fast_speed * (gsl::at(fast_wave_vector, i) - gsl::at(input_state, i)) +
        rotational_speed *
            (gsl::at(contact_vector, i) - gsl::at(fast_wave_vector, i)) -
        ray_speed * gsl::at(contact_vector, i);
  }
  return result;
}

Result hlld_flux(const gsl::not_null<srmhd::StateVector*> flux,
                 const srmhd::PrimitiveState& left,
                 const srmhd::PrimitiveState& right,
                 const double normal_magnetic_field,
                 const double adiabatic_index, const double ray_speed) {
  std::array<double, 2> outer_speeds{{-1.0, 1.0}};
  const auto left_bounds =
      srmhd::fast_speed_bounds(left, normal_magnetic_field);
  const auto right_bounds =
      srmhd::fast_speed_bounds(right, normal_magnetic_field);
  if (left_bounds.has_value() and right_bounds.has_value()) {
    outer_speeds = {{std::min((*left_bounds)[0], (*right_bounds)[0]),
                     std::max((*left_bounds)[1], (*right_bounds)[1])}};
  }
  return hlld_flux(flux, left, right, normal_magnetic_field, adiabatic_index,
                   ray_speed, outer_speeds);
}

Result hlld_flux(const gsl::not_null<srmhd::StateVector*> flux,
                 const srmhd::PrimitiveState& left,
                 const srmhd::PrimitiveState& right,
                 const double normal_magnetic_field,
                 const double adiabatic_index, const double ray_speed,
                 const std::array<double, 2>& outer_speeds) {
  srmhd::StateVector left_state{};
  srmhd::StateVector left_flux{};
  srmhd::StateVector right_state{};
  srmhd::StateVector right_flux{};
  const double left_total_pressure = srmhd::state_and_flux(
      make_not_null(&left_state), make_not_null(&left_flux), left,
      normal_magnetic_field);
  const double right_total_pressure = srmhd::state_and_flux(
      make_not_null(&right_state), make_not_null(&right_flux), right,
      normal_magnetic_field);
  const double left_speed = outer_speeds[0];
  const double right_speed = outer_speeds[1];
  if (left_speed >= ray_speed) {
    *flux = srmhd::flux_on_ray(left_state, left_flux, ray_speed);
    return {Outcome::Supersonic, 0, 0.0};
  }
  if (right_speed <= ray_speed) {
    *flux = srmhd::flux_on_ray(right_state, right_flux, ray_speed);
    return {Outcome::Supersonic, 0, 0.0};
  }
  const srmhd::StateVector hll_state = srmhd::hll_state(
      left_state, left_flux, right_state, right_flux, left_speed, right_speed);
  const srmhd::StateVector hll_flux = srmhd::hll_flux(
      left_state, left_flux, right_state, right_flux, left_speed, right_speed);
  size_t evaluations = 0;
  bool from_quadratic = false;
  const auto seed =
      seed_pressure(make_not_null(&from_quadratic), hll_state, hll_flux,
                    normal_magnetic_field, left_total_pressure,
                    right_total_pressure, adiabatic_index);
  if (seed.has_value()) {
    const JumpVector left_jump = jump_vector(left_state, left_flux, left_speed);
    const JumpVector right_jump =
        jump_vector(right_state, right_flux, right_speed);
    const auto fan =
        find_root(make_not_null(&evaluations), left_jump, right_jump,
                  left_speed, right_speed, normal_magnetic_field, *seed);
    if (fan.has_value() and
        fast_wave_states_are_physical(*fan, left_jump, right_jump, left_speed,
                                      right_speed, normal_magnetic_field)) {
      *flux =
          sample_fan(*fan, left_state, left_flux, right_state, right_flux,
                     left_speed, right_speed, normal_magnetic_field, ray_speed);
      if (std::all_of(flux->begin(), flux->end(),
                      [](const double f) { return std::isfinite(f); })) {
        return {
            from_quadratic ? Outcome::FanFromQuadraticSeed : Outcome::FiveWave,
            evaluations, fan->residual};
      }
    }
  }
  *flux = srmhd::flux_on_ray(hll_state, hll_flux, ray_speed);
  return {Outcome::Hll, evaluations, 0.0};
}
}  // namespace grmhd::ValenciaDivClean::BoundaryCorrections::HlldKernel_detail
