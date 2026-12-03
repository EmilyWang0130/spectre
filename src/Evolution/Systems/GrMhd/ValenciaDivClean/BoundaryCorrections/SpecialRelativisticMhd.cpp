// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/SpecialRelativisticMhd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>

#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"

namespace grmhd::ValenciaDivClean::SpecialRelativisticMhd_detail {
namespace {
// What the characteristic speeds of a state along the normal are built from.
struct SpeedInputs {
  double normal_velocity;
  double lorentz_factor;
  // b^0 = W (v.B) and b^n = B^n / W + b^0 v_n
  double comoving_field_time_component;
  double comoving_field_normal_component;
  // w = rho h + b^2
  double total_enthalpy_density;
  // rho h (1 - c_s^2) and b^2 + rho h c_s^2, the coefficients of a^4 and of
  // -a^2 G in the magnetosonic quartic
  double quartic_coefficient;
  double quadratic_coefficient;
  double sound_speed_squared;
  // The bounds that drop the direction of the field. They lie outside the
  // fast speeds.
  std::array<double, 2> fast_speed_bounds;
};

std::optional<SpeedInputs> speed_inputs(const PrimitiveState& primitives,
                                        const double normal_magnetic_field) {
  const auto& v = primitives.velocity;
  const std::array<double, 3> b{{normal_magnetic_field,
                                 primitives.transverse_magnetic_field[0],
                                 primitives.transverse_magnetic_field[1]}};
  const double v_squared = square(v[0]) + square(v[1]) + square(v[2]);
  const double b_squared = square(b[0]) + square(b[1]) + square(b[2]);
  const double b_dot_v = b[0] * v[0] + b[1] * v[1] + b[2] * v[2];
  const double enthalpy_density =
      primitives.rest_mass_density *
          (1.0 + primitives.specific_internal_energy) +
      primitives.pressure;
  const double sound_speed_squared = primitives.sound_speed_squared;
  if (not(std::isfinite(v_squared) and std::isfinite(b_squared) and
          std::isfinite(enthalpy_density) and
          std::isfinite(sound_speed_squared))) {
    return std::nullopt;
  }
  if (v_squared >= 1.0 or enthalpy_density <= 0.0 or
      sound_speed_squared < 0.0 or sound_speed_squared > 1.0) {
    return std::nullopt;
  }
  const double one_minus_v_squared = 1.0 - v_squared;
  const double lorentz_factor = 1.0 / std::sqrt(one_minus_v_squared);
  const double comoving_b_squared =
      b_squared * one_minus_v_squared + square(b_dot_v);
  SpeedInputs result{};
  result.normal_velocity = v[0];
  result.lorentz_factor = lorentz_factor;
  result.comoving_field_time_component = lorentz_factor * b_dot_v;
  result.comoving_field_normal_component =
      b[0] / lorentz_factor + result.comoving_field_time_component * v[0];
  result.total_enthalpy_density = enthalpy_density + comoving_b_squared;
  result.quartic_coefficient = enthalpy_density * (1.0 - sound_speed_squared);
  result.quadratic_coefficient =
      comoving_b_squared + enthalpy_density * sound_speed_squared;
  result.sound_speed_squared = sound_speed_squared;
  const double alfven_speed_squared =
      comoving_b_squared / result.total_enthalpy_density;
  const double fast_speed_squared =
      sound_speed_squared + alfven_speed_squared * (1.0 - sound_speed_squared);
  const double denominator = 1.0 - v_squared * fast_speed_squared;
  const double discriminant = std::max(
      0.0, fast_speed_squared * one_minus_v_squared *
               (denominator - square(v[0]) * (1.0 - fast_speed_squared)));
  const double center = v[0] * (1.0 - fast_speed_squared);
  result.fast_speed_bounds = {
      {std::max(-1.0, (center - std::sqrt(discriminant)) / denominator),
       std::min(1.0, (center + std::sqrt(discriminant)) / denominator)}};
  return result;
}

// The magnetosonic quartic and its derivative at the speed lambda.
double quartic(const gsl::not_null<double*> derivative,
               const SpeedInputs& inputs, const double lambda) {
  const double a = inputs.lorentz_factor * (inputs.normal_velocity - lambda);
  const double g = 1.0 - square(lambda);
  const double field = inputs.comoving_field_normal_component -
                       lambda * inputs.comoving_field_time_component;
  *derivative =
      -4.0 * inputs.quartic_coefficient * inputs.lorentz_factor * cube(a) +
      2.0 * inputs.quadratic_coefficient * a *
          (inputs.lorentz_factor * g + lambda * a) -
      2.0 * inputs.sound_speed_squared * field *
          (inputs.comoving_field_time_component * g + lambda * field);
  return inputs.quartic_coefficient * square(square(a)) -
         inputs.quadratic_coefficient * square(a) * g +
         inputs.sound_speed_squared * square(field) * g;
}

// Newton's steps are accepted as converged below this size relative to the
// speed (or to speed_floor for a speed near zero), or once they stop
// shrinking below loose_step, which is the round-off floor of a root that is
// nearly double.
constexpr double step_tolerance = 4.0 * std::numeric_limits<double>::epsilon();
constexpr double speed_floor = 1.0e-3;
constexpr double loose_step = 1.0e-6;
constexpr size_t max_iterations = 100;

// The fast speed on the side `direction` (-1 left-going, +1 right-going).
// Outside the fast speed the quartic is positive and grows away from it, so
// Newton's method from outside approaches the root monotonically. The bound
// is the first point; if round-off put it inside, where the derivative has
// the other sign, the iteration starts again from the light cone, where the
// quartic is rho h (1 - c_s^2) W^4 (v_n -+ 1)^4 > 0.
std::optional<double> fast_speed(const SpeedInputs& inputs,
                                 const double direction) {
  double lambda = direction < 0.0 ? inputs.fast_speed_bounds[0]
                                  : inputs.fast_speed_bounds[1];
  bool restarted = false;
  double previous_step = std::numeric_limits<double>::infinity();
  for (size_t iteration = 0; iteration < max_iterations; ++iteration) {
    double derivative = 0.0;
    const double value = quartic(make_not_null(&derivative), inputs, lambda);
    if (value == 0.0) {
      return lambda;
    }
    if (not(direction * derivative > 0.0)) {
      if (restarted) {
        return std::nullopt;
      }
      restarted = true;
      lambda = direction;
      previous_step = std::numeric_limits<double>::infinity();
      continue;
    }
    const double step = std::abs(value / derivative);
    lambda -= value / derivative;
    if (not std::isfinite(lambda)) {
      return std::nullopt;
    }
    if (step <= step_tolerance * std::max(std::abs(lambda), speed_floor) or
        (step >= previous_step and step < loose_step)) {
      return lambda;
    }
    previous_step = step;
  }
  return std::nullopt;
}

// The slow speed between v_n and the Alfven speed of its side. The quartic is
// c_s^2 (B^n / W)^2 (1 - v_n^2) >= 0 at v_n, negative between the slow and
// the fast speed, and the Alfven speed lies between those two: Newton's
// method in that bracket, with bisection whenever a step would leave it.
// Where the quartic does not come out negative at the Alfven speed, the
// Alfven speed is itself a root to round-off. It is the slow speed if the
// quartic falls towards it from the side of v_n. Otherwise it is the fast
// speed (the field along the normal and faster than sound), and the bracket
// ends just inside it.
double slow_speed(const SpeedInputs& inputs, const double alfven_speed) {
  double inner = inputs.normal_velocity;
  double outer = alfven_speed;
  double derivative = 0.0;
  if (not(quartic(make_not_null(&derivative), inputs, inner) > 0.0)) {
    return inner;
  }
  if (not(quartic(make_not_null(&derivative), inputs, outer) < 0.0)) {
    if (not((outer - inner) * derivative > 0.0)) {
      return outer;
    }
    // Points the fractions 1e-8, 1e-6, 1e-4, 1e-2 and 1 (to round-off) of
    // the bracket in from its outer end.
    bool found = false;
    double fraction = 1.0e-8;
    for (size_t attempt = 0; attempt < 5; ++attempt) {
      const double candidate = outer - fraction * (outer - inner);
      if (quartic(make_not_null(&derivative), inputs, candidate) < 0.0) {
        outer = candidate;
        found = true;
        break;
      }
      fraction *= 100.0;
    }
    if (not found) {
      return alfven_speed;
    }
  }
  double lambda = 0.5 * (inner + outer);
  for (size_t iteration = 0; iteration < max_iterations; ++iteration) {
    const double value = quartic(make_not_null(&derivative), inputs, lambda);
    if (value > 0.0) {
      inner = lambda;
    } else if (value < 0.0) {
      outer = lambda;
    } else {
      return lambda;
    }
    double next = 0.5 * (inner + outer);
    if (derivative != 0.0) {
      const double newton = lambda - value / derivative;
      if ((newton - inner) * (newton - outer) < 0.0) {
        next = newton;
      }
    }
    const double step = std::abs(next - lambda);
    lambda = next;
    if (step <= step_tolerance * std::max(std::abs(lambda), speed_floor)) {
      return lambda;
    }
  }
  return lambda;
}

std::array<double, 2> alfven_speeds(const SpeedInputs& inputs,
                                    const double normal_magnetic_field) {
  const double sign = normal_magnetic_field > 0.0 ? 1.0 : -1.0;
  const double field = std::abs(normal_magnetic_field) / inputs.lorentz_factor;
  const double eta =
      std::sqrt(inputs.total_enthalpy_density) * inputs.lorentz_factor;
  return {{inputs.normal_velocity -
               field / (eta - sign * inputs.comoving_field_time_component),
           inputs.normal_velocity +
               field / (eta + sign * inputs.comoving_field_time_component)}};
}
}  // namespace

double state_and_flux(const gsl::not_null<StateVector*> state,
                      const gsl::not_null<StateVector*> flux,
                      const PrimitiveState& primitives,
                      const double normal_magnetic_field) {
  const auto& v = primitives.velocity;
  const std::array<double, 3> b{{normal_magnetic_field,
                                 primitives.transverse_magnetic_field[0],
                                 primitives.transverse_magnetic_field[1]}};
  const double v_squared = square(v[0]) + square(v[1]) + square(v[2]);
  const double b_squared = square(b[0]) + square(b[1]) + square(b[2]);
  const double b_dot_v = b[0] * v[0] + b[1] * v[1] + b[2] * v[2];
  const double one_minus_v_squared = 1.0 - v_squared;
  const double lorentz_factor_squared = 1.0 / one_minus_v_squared;
  const double lorentz_factor = std::sqrt(lorentz_factor_squared);
  const double comoving_b_squared =
      b_squared * one_minus_v_squared + square(b_dot_v);
  const double total_pressure = primitives.pressure + 0.5 * comoving_b_squared;
  // rho h - rho
  const double internal_enthalpy_density =
      primitives.rest_mass_density * primitives.specific_internal_energy +
      primitives.pressure;
  const double density = primitives.rest_mass_density * lorentz_factor;
  const double momentum_coefficient =
      (primitives.rest_mass_density + internal_enthalpy_density) *
          lorentz_factor_squared +
      b_squared;
  (*state)[density_index] = density;
  for (size_t k = 0; k < 3; ++k) {
    gsl::at(*state, normal_momentum_index + k) =
        momentum_coefficient * gsl::at(v, k) - b_dot_v * gsl::at(b, k);
  }
  // rho h W^2 - rho W = rho W (W - 1) + (rho h - rho) W^2, and
  // W - 1 = W^2 v^2 / (W + 1)
  (*state)[energy_index] =
      density * lorentz_factor_squared * v_squared / (lorentz_factor + 1.0) +
      internal_enthalpy_density * lorentz_factor_squared - total_pressure +
      b_squared;
  (*state)[first_transverse_field_index] = b[1];
  (*state)[second_transverse_field_index] = b[2];

  (*flux)[density_index] = density * v[0];
  for (size_t k = 0; k < 3; ++k) {
    gsl::at(*flux, normal_momentum_index + k) =
        gsl::at(*state, normal_momentum_index + k) * v[0] -
        b[0] * (gsl::at(b, k) * one_minus_v_squared + b_dot_v * gsl::at(v, k));
  }
  (*flux)[normal_momentum_index] += total_pressure;
  (*flux)[energy_index] = (*state)[normal_momentum_index] - density * v[0];
  (*flux)[first_transverse_field_index] = b[1] * v[0] - b[0] * v[1];
  (*flux)[second_transverse_field_index] = b[2] * v[0] - b[0] * v[2];
  return total_pressure;
}

std::optional<std::array<double, 2>> fast_speed_bounds(
    const PrimitiveState& primitives, const double normal_magnetic_field) {
  const auto inputs = speed_inputs(primitives, normal_magnetic_field);
  if (not inputs.has_value()) {
    return std::nullopt;
  }
  return inputs->fast_speed_bounds;
}

std::optional<std::array<double, 4>> magnetosonic_speeds(
    const PrimitiveState& primitives, const double normal_magnetic_field) {
  const auto inputs = speed_inputs(primitives, normal_magnetic_field);
  if (not inputs.has_value()) {
    return std::nullopt;
  }
  const auto left = fast_speed(*inputs, -1.0);
  const auto right = fast_speed(*inputs, 1.0);
  if (not(left.has_value() and right.has_value())) {
    return std::nullopt;
  }
  const auto alfven = alfven_speeds(*inputs, normal_magnetic_field);
  return std::array<double, 4>{{*left, slow_speed(*inputs, alfven[0]),
                                slow_speed(*inputs, alfven[1]), *right}};
}

StateVector flux_on_ray(const StateVector& state, const StateVector& flux,
                        const double ray_speed) {
  StateVector result{};
  for (size_t i = 0; i < number_of_components; ++i) {
    gsl::at(result, i) = gsl::at(flux, i) - ray_speed * gsl::at(state, i);
  }
  return result;
}

StateVector hll_state(const StateVector& left_state,
                      const StateVector& left_flux,
                      const StateVector& right_state,
                      const StateVector& right_flux, const double left_speed,
                      const double right_speed) {
  const double inverse_width = 1.0 / (right_speed - left_speed);
  StateVector result{};
  for (size_t k = 0; k < number_of_components; ++k) {
    gsl::at(result, k) = (right_speed * gsl::at(right_state, k) -
                          left_speed * gsl::at(left_state, k) +
                          gsl::at(left_flux, k) - gsl::at(right_flux, k)) *
                         inverse_width;
  }
  return result;
}

StateVector hll_flux(const StateVector& left_state,
                     const StateVector& left_flux,
                     const StateVector& right_state,
                     const StateVector& right_flux, const double left_speed,
                     const double right_speed) {
  const double inverse_width = 1.0 / (right_speed - left_speed);
  StateVector result{};
  for (size_t k = 0; k < number_of_components; ++k) {
    gsl::at(result, k) =
        (right_speed * gsl::at(left_flux, k) -
         left_speed * gsl::at(right_flux, k) +
         left_speed * right_speed *
             (gsl::at(right_state, k) - gsl::at(left_state, k))) *
        inverse_width;
  }
  return result;
}

std::optional<double> ideal_gas_total_pressure(
    const StateVector& state, const double normal_magnetic_field,
    const double adiabatic_index) {
  const double density = state[density_index];
  const std::array<double, 3> s{{state[normal_momentum_index],
                                 state[first_transverse_momentum_index],
                                 state[second_transverse_momentum_index]}};
  const std::array<double, 3> b{{normal_magnetic_field,
                                 state[first_transverse_field_index],
                                 state[second_transverse_field_index]}};
  const double tau = state[energy_index];
  const double s_squared = square(s[0]) + square(s[1]) + square(s[2]);
  const double b_squared = square(b[0]) + square(b[1]) + square(b[2]);
  const double s_dot_b_squared =
      square(s[0] * b[0] + s[1] * b[1] + s[2] * b[2]);
  if (not std::isfinite(density) or not std::isfinite(tau) or
      not std::isfinite(s_squared) or not std::isfinite(b_squared) or
      density <= 0.0) {
    return std::nullopt;
  }
  const double pressure_over_internal_enthalpy =
      (adiabatic_index - 1.0) / adiabatic_index;
  const double perpendicular_term = b_squared * s_squared - s_dot_b_squared;

  // v^2, the Lorentz factor and rho h - rho as functions of
  // z - D = rho h W^2 - D; false where z <= 0 or v^2 >= 1.
  struct Kinematics {
    double v_squared;
    double lorentz_factor;
    double internal_enthalpy_density;
    double inverse_z_plus_b_squared;
  };
  const auto kinematics = [&](const gsl::not_null<Kinematics*> result,
                              const double z_minus_density) {
    const double z = z_minus_density + density;
    if (not(z > 0.0)) {
      return false;
    }
    result->inverse_z_plus_b_squared = 1.0 / (z + b_squared);
    result->v_squared = s_dot_b_squared / square(z) *
                            result->inverse_z_plus_b_squared *
                            (result->inverse_z_plus_b_squared * z + 1.0) +
                        s_squared * square(result->inverse_z_plus_b_squared);
    if (not(result->v_squared < 1.0)) {
      return false;
    }
    result->lorentz_factor = 1.0 / std::sqrt(1.0 - result->v_squared);
    // z / W^2 - D / W without the cancellation at small velocities
    result->internal_enthalpy_density =
        z_minus_density * (1.0 - result->v_squared) -
        density * result->v_squared / (result->lorentz_factor + 1.0);
    return true;
  };

  // The first guess: the larger root of
  // 3 z^2 - 4 (E - B^2) z + S^2 + B^4 - 2 E B^2 = 0, E = tau + D, and not
  // below D.
  const double energy = tau + density;
  const double linear = -4.0 * (energy - b_squared);
  const double constant =
      s_squared - 2.0 * energy * b_squared + square(b_squared);
  double z_minus_density =
      std::max(density,
               (-linear +
                std::sqrt(std::max(0.0, square(linear) - 12.0 * constant))) /
                   6.0) -
      density;
  constexpr size_t max_newton_iterations = 100;
  constexpr double newton_tolerance = 1.0e-14;
  constexpr double residual_floor =
      4.0 * std::numeric_limits<double>::epsilon();
  Kinematics now{};
  bool converged = false;
  for (size_t iteration = 0; iteration < max_newton_iterations; ++iteration) {
    if (not kinematics(make_not_null(&now), z_minus_density)) {
      return std::nullopt;
    }
    const double z = z_minus_density + density;
    const double y = now.inverse_z_plus_b_squared;
    const double pressure =
        pressure_over_internal_enthalpy * now.internal_enthalpy_density;
    const double residual = z_minus_density +
                            0.5 * (b_squared + perpendicular_term * square(y)) -
                            (tau + pressure);
    const double v_squared_derivative =
        -2.0 * square(y) *
        (3.0 * s_dot_b_squared / square(z) +
         y * (s_dot_b_squared / cube(z) * square(b_squared) + s_squared));
    const double internal_enthalpy_derivative =
        1.0 - now.v_squared -
        0.5 * now.lorentz_factor *
            (density +
             2.0 * now.internal_enthalpy_density * now.lorentz_factor) *
            v_squared_derivative;
    const double residual_derivative =
        1.0 - pressure_over_internal_enthalpy * internal_enthalpy_derivative -
        perpendicular_term * cube(y);
    if (residual_derivative == 0.0) {
      return std::nullopt;
    }
    const double step = residual / residual_derivative;
    z_minus_density -= step;
    // Converged when the step is at round-off of z, or when the residual is
    // at the round-off of its own terms: in a strongly magnetized state
    // B^2 and tau are much larger than z and the second comes first.
    if (std::abs(step) <= newton_tolerance * (z_minus_density + density) or
        std::abs(residual) <=
            residual_floor * (z + b_squared + std::abs(tau))) {
      converged = true;
      break;
    }
  }
  if (not(converged and kinematics(make_not_null(&now), z_minus_density))) {
    return std::nullopt;
  }
  const double z = z_minus_density + density;
  const double pressure =
      pressure_over_internal_enthalpy * now.internal_enthalpy_density;
  if (pressure <= 0.0 or z <= 0.0 or not std::isfinite(pressure)) {
    return std::nullopt;
  }
  // b^2 = B^2 (1 - v^2) + (v.B)^2 with v.B = S.B / z
  const double comoving_b_squared =
      b_squared * (1.0 - now.v_squared) + s_dot_b_squared / square(z);
  return pressure + 0.5 * comoving_b_squared;
}
}  // namespace grmhd::ValenciaDivClean::SpecialRelativisticMhd_detail
