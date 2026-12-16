// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/HllxKernel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <utility>

#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/HlldKernel.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/SpecialRelativisticMhd.hpp"
#include "Utilities/Gsl.hpp"

// Products such as w2 * vb * vb are written out rather than with square(), in
// the order the solver was validated in: faces where the iteration is on the
// edge of converging take the same path only under the same rounding.
namespace grmhd::ValenciaDivClean::BoundaryCorrections::HllxKernel_detail {
namespace {
namespace hlld = HlldKernel_detail;
namespace srmhd = SpecialRelativisticMhd_detail;
using Matrix = std::array<std::array<double, 7>, 7>;

// A state vector or flux with the energy E = tau + D in place of tau.
srmhd::StateVector with_rest_mass_energy(const srmhd::StateVector& vector) {
  srmhd::StateVector result = vector;
  result[srmhd::energy_index] =
      vector[srmhd::energy_index] + vector[srmhd::density_index];
  return result;
}

// The rotational front of one side and the vector R_s = lambda_s U_a - F_a of
// the state behind it for the slow front: `fast` is the state behind the fast
// front, `eta` and `k` its root and vector K, `fast_pressure` its total
// pressure and `field` the trial transverse field behind the rotational front.
void rotational_front(const gsl::not_null<AuxiliaryState*> rotational,
                      const gsl::not_null<srmhd::StateVector*> slow_jump,
                      const Context& context, const bool right,
                      const double fast_pressure,
                      const std::array<double, 2>& field,
                      const AuxiliaryState& fast, const double eta,
                      const std::array<double, 3>& k) {
  const double bx = context.normal_magnetic_field;
  const double sa = k[0];
  const double ss = right ? context.right_slow_speed : context.left_slow_speed;
  const std::array<double, 3> va = rotational_velocity(k, eta, field, bx);
  const double da = fast[0] * (sa - fast[1]) / (sa - va[0]);
  *rotational = {
      {da, va[0], va[1], va[2], field[0], field[1], eta * eta, fast_pressure}};
  const srmhd::StateVector ua = auxiliary_state_vector(*rotational, bx);
  const srmhd::StateVector fa = auxiliary_flux(*rotational, bx);
  for (size_t i = 0; i < srmhd::number_of_components; ++i) {
    gsl::at(*slow_jump, i) = ss * gsl::at(ua, i) - gsl::at(fa, i);
  }
}

// The fast front of one side at its total pressure, its root eta and vector
// K, and then the rotational front.
void side_of_fan(const gsl::not_null<AuxiliaryState*> fast,
                 const gsl::not_null<double*> eta,
                 const gsl::not_null<std::array<double, 3>*> k,
                 const gsl::not_null<AuxiliaryState*> rotational,
                 const gsl::not_null<srmhd::StateVector*> slow_jump,
                 const Context& context, const bool right,
                 const double fast_pressure,
                 const std::array<double, 2>& field) {
  const double bx = context.normal_magnetic_field;
  const double sign = bx >= 0.0 ? 1.0 : -1.0;
  if (right) {
    *fast = jump_map(context.right_jump, context.right_fast_speed, bx,
                     fast_pressure);
    *eta = sign * std::sqrt(std::max((*fast)[6], 0.0));
  } else {
    *fast =
        jump_map(context.left_jump, context.left_fast_speed, bx, fast_pressure);
    *eta = -sign * std::sqrt(std::max((*fast)[6], 0.0));
  }
  *k = k_vector(*fast, bx, *eta);
  rotational_front(rotational, slow_jump, context, right, fast_pressure, field,
                   *fast, *eta, *k);
}

// The residuals scaled by the rows and their norm; false if it is not finite.
bool scaled_residual(const gsl::not_null<std::array<double, 7>*> scaled,
                     const gsl::not_null<double*> norm, const SevenWaveFan& fan,
                     const std::array<double, 7>& row) {
  double sum = 0.0;
  for (size_t i = 0; i < 7; ++i) {
    gsl::at(*scaled, i) = gsl::at(fan.residual, i) / gsl::at(row, i);
    sum += gsl::at(*scaled, i) * gsl::at(*scaled, i);
  }
  *norm = std::sqrt(sum);
  return std::isfinite(*norm);
}

// Gaussian elimination with partial pivoting for the 7 x 7 system A x = b,
// which it overwrites; false if a pivot is below `smallest_pivot` or the
// solution is not finite.
bool solve_linear_system(const gsl::not_null<std::array<double, 7>*> x,
                         const gsl::not_null<Matrix*> a_ptr,
                         const gsl::not_null<std::array<double, 7>*> b_ptr) {
  Matrix& a = *a_ptr;
  std::array<double, 7>& b = *b_ptr;
  for (size_t k = 0; k < 7; ++k) {
    size_t pivot = k;
    double largest = std::abs(gsl::at(gsl::at(a, k), k));
    for (size_t i = k + 1; i < 7; ++i) {
      if (std::abs(gsl::at(gsl::at(a, i), k)) > largest) {
        largest = std::abs(gsl::at(gsl::at(a, i), k));
        pivot = i;
      }
    }
    if (not(largest > smallest_pivot)) {
      return false;
    }
    if (pivot != k) {
      std::swap(gsl::at(a, k), gsl::at(a, pivot));
      std::swap(gsl::at(b, k), gsl::at(b, pivot));
    }
    for (size_t i = k + 1; i < 7; ++i) {
      const double factor =
          gsl::at(gsl::at(a, i), k) / gsl::at(gsl::at(a, k), k);
      for (size_t j = k; j < 7; ++j) {
        gsl::at(gsl::at(a, i), j) -= factor * gsl::at(gsl::at(a, k), j);
      }
      gsl::at(b, i) -= factor * gsl::at(b, k);
    }
  }
  for (size_t i = 7; i-- > 0;) {
    double sum = gsl::at(b, i);
    for (size_t j = i + 1; j < 7; ++j) {
      sum -= gsl::at(gsl::at(a, i), j) * gsl::at(*x, j);
    }
    gsl::at(*x, i) = sum / gsl::at(gsl::at(a, i), i);
  }
  return std::all_of(x->begin(), x->end(),
                     [](const double value) { return std::isfinite(value); });
}
}  // namespace

srmhd::StateVector auxiliary_state_vector(const AuxiliaryState& state,
                                          const double normal_magnetic_field) {
  const double bx = normal_magnetic_field;
  const double v0 = state[1];
  const double v1 = state[2];
  const double v2 = state[3];
  const double by = state[4];
  const double bz = state[5];
  const double wt = state[6];
  const double pt = state[7];
  const double w2 = 1.0 / (1.0 - (v0 * v0 + v1 * v1 + v2 * v2));
  const double vb = v0 * bx + v1 * by + v2 * bz;
  return {{state[0], wt * w2 * v0 - (vb * bx + w2 * vb * vb * v0),
           wt * w2 * v1 - (vb * by + w2 * vb * vb * v1),
           wt * w2 * v2 - (vb * bz + w2 * vb * vb * v2),
           wt * w2 - pt - w2 * vb * vb, by, bz}};
}

srmhd::StateVector auxiliary_flux(const AuxiliaryState& state,
                                  const double normal_magnetic_field) {
  const double bx = normal_magnetic_field;
  const double v0 = state[1];
  const double v1 = state[2];
  const double v2 = state[3];
  const double by = state[4];
  const double bz = state[5];
  const double wt = state[6];
  const double pt = state[7];
  const double w2 = 1.0 / (1.0 - (v0 * v0 + v1 * v1 + v2 * v2));
  const double vb = v0 * bx + v1 * by + v2 * bz;
  const double bk0 =
      bx * bx / w2 + vb * (bx * v0 + bx * v0) + w2 * vb * vb * v0 * v0;
  const double bk1 =
      by * bx / w2 + vb * (by * v0 + bx * v1) + w2 * vb * vb * v1 * v0;
  const double bk2 =
      bz * bx / w2 + vb * (bz * v0 + bx * v2) + w2 * vb * vb * v2 * v0;
  return {{state[0] * v0, wt * w2 * v0 * v0 - bk0 + pt, wt * w2 * v1 * v0 - bk1,
           wt * w2 * v2 * v0 - bk2,
           wt * w2 * v0 - (vb * bx + w2 * vb * vb * v0), by * v0 - bx * v1,
           bz * v0 - bx * v2}};
}

AuxiliaryState jump_map(const srmhd::StateVector& jump, const double speed,
                        const double normal_magnetic_field,
                        const double total_pressure) {
  const double s = speed;
  const double bx = normal_magnetic_field;
  const double pt = total_pressure;
  const double rd = jump[0];
  const double rmx = jump[1];
  const double rmy = jump[2];
  const double rmz = jump[3];
  const double re = jump[4];
  const double rby = jump[5];
  const double rbz = jump[6];
  const double aa = rmx - s * re + pt * (1.0 - s * s);
  const double gg = rby * rby + rbz * rbz;
  const double cc = rmy * rby + rmz * rbz;
  const double qq = -aa - gg + bx * bx * (1.0 - s * s);
  const double xx = bx * (aa * s * bx + cc) - (aa + gg) * (s * pt + re);
  const double vx = (bx * (aa * bx + s * cc) - (aa + gg) * (pt + rmx)) / xx;
  const double vy = (qq * rmy + rby * (cc + bx * (s * rmx - re))) / xx;
  const double vz = (qq * rmz + rbz * (cc + bx * (s * rmx - re))) / xx;
  return {{rd / (s - vx), vx, vy, vz, (rby - bx * vy) / (s - vx),
           (rbz - bx * vz) / (s - vx),
           pt + (re - (vx * rmx + vy * rmy + vz * rmz)) / (s - vx), pt}};
}

std::array<double, 3> k_vector(const AuxiliaryState& state,
                               const double normal_magnetic_field,
                               const double eta) {
  const double bx = normal_magnetic_field;
  const double v0 = state[1];
  const double v1 = state[2];
  const double v2 = state[3];
  const double w2 = 1.0 / (1.0 - (v0 * v0 + v1 * v1 + v2 * v2));
  const double vb = v0 * bx + v1 * state[4] + v2 * state[5];
  const double den = w2 * (eta + vb);
  return {{v0 + bx / den, v1 + state[4] / den, v2 + state[5] / den}};
}

std::array<double, 3> rotational_velocity(
    const std::array<double, 3>& k, const double eta,
    const std::array<double, 2>& transverse_magnetic_field,
    const double normal_magnetic_field) {
  const double bx = normal_magnetic_field;
  const auto& bt = transverse_magnetic_field;
  const double k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
  const double kb = k[0] * bx + k[1] * bt[0] + k[2] * bt[1];
  const double f = (1.0 - k2) / (eta - kb);
  return {{k[0] - bx * f, k[1] - bt[0] * f, k[2] - bt[1] * f}};
}

double closure_residual(const AuxiliaryState& state,
                        const double normal_magnetic_field,
                        const double adiabatic_index) {
  const double bx = normal_magnetic_field;
  const double gamma = adiabatic_index;
  const double v0 = state[1];
  const double v1 = state[2];
  const double v2 = state[3];
  const double by = state[4];
  const double bz = state[5];
  const double v2s = v0 * v0 + v1 * v1 + v2 * v2;
  const double vb = v0 * bx + v1 * by + v2 * bz;
  const double bs = (bx * bx + by * by + bz * bz) * (1.0 - v2s) + vb * vb;
  return state[6] - bs - state[0] * std::sqrt(1.0 - v2s) -
         gamma / (gamma - 1.0) * (state[7] - 0.5 * bs);
}

SevenWaveFan evaluate_fan(const Unknowns& z, const Context& context) {
  const double bx = context.normal_magnetic_field;
  SevenWaveFan fan{};
  side_of_fan(make_not_null(&fan.left_fast), make_not_null(&fan.left_eta),
              make_not_null(&fan.left_k), make_not_null(&fan.left_rotational),
              make_not_null(&fan.left_slow_jump), context, false, z[0],
              {{z[3], z[4]}});
  side_of_fan(make_not_null(&fan.right_fast), make_not_null(&fan.right_eta),
              make_not_null(&fan.right_k), make_not_null(&fan.right_rotational),
              make_not_null(&fan.right_slow_jump), context, true, z[1],
              {{z[5], z[6]}});
  fan.left_rotational_speed = fan.left_k[0];
  fan.right_rotational_speed = fan.right_k[0];
  fan.left_slow =
      jump_map(fan.left_slow_jump, context.left_slow_speed, bx, z[2]);
  fan.right_slow =
      jump_map(fan.right_slow_jump, context.right_slow_speed, bx, z[2]);
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(fan.residual, i) =
        gsl::at(fan.left_slow, 1 + i) - gsl::at(fan.right_slow, 1 + i);
  }
  fan.residual[3] = fan.left_slow[4] - fan.right_slow[4];
  fan.residual[4] = fan.left_slow[5] - fan.right_slow[5];
  fan.residual[5] =
      closure_residual(fan.left_slow, bx, context.adiabatic_index);
  fan.residual[6] =
      closure_residual(fan.right_slow, bx, context.adiabatic_index);
  fan.contact_speed = 0.5 * (fan.left_slow[1] + fan.right_slow[1]);
  return fan;
}

std::array<double, 7> residual_column(const Context& context, const Unknowns& z,
                                      const SevenWaveFan& fan, const size_t k,
                                      const double z_k) {
  // Each unknown feeds one part of the fan: the pressure behind the left fast
  // front (k = 0) and the left trial field (3, 4) the left side up to its
  // slow front, those of the right side (1; 5, 6) the right side, and the
  // pressure at the contact (2) the two slow fronts.
  const double bx = context.normal_magnetic_field;
  const double gamma = context.adiabatic_index;
  std::array<double, 7> result{};
  AuxiliaryState fast{};
  AuxiliaryState rotational{};
  double eta = 0.0;
  std::array<double, 3> k_vec{};
  srmhd::StateVector slow_jump{};
  if (k == 2) {
    const AuxiliaryState left_slow =
        jump_map(fan.left_slow_jump, context.left_slow_speed, bx, z_k);
    const AuxiliaryState right_slow =
        jump_map(fan.right_slow_jump, context.right_slow_speed, bx, z_k);
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(result, i) =
          gsl::at(left_slow, 1 + i) - gsl::at(right_slow, 1 + i);
    }
    result[3] = left_slow[4] - right_slow[4];
    result[4] = left_slow[5] - right_slow[5];
    result[5] = closure_residual(left_slow, bx, gamma);
    result[6] = closure_residual(right_slow, bx, gamma);
  } else if (k == 0 or k == 3 or k == 4) {
    const std::array<double, 2> field{
        {k == 3 ? z_k : z[3], k == 4 ? z_k : z[4]}};
    if (k == 0) {
      side_of_fan(make_not_null(&fast), make_not_null(&eta),
                  make_not_null(&k_vec), make_not_null(&rotational),
                  make_not_null(&slow_jump), context, false, z_k, field);
    } else {
      rotational_front(make_not_null(&rotational), make_not_null(&slow_jump),
                       context, false, z[0], field, fan.left_fast, fan.left_eta,
                       fan.left_k);
    }
    const AuxiliaryState left_slow =
        jump_map(slow_jump, context.left_slow_speed, bx, z[2]);
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(result, i) =
          gsl::at(left_slow, 1 + i) - gsl::at(fan.right_slow, 1 + i);
    }
    result[3] = left_slow[4] - fan.right_slow[4];
    result[4] = left_slow[5] - fan.right_slow[5];
    result[5] = closure_residual(left_slow, bx, gamma);
    result[6] = fan.residual[6];
  } else {
    const std::array<double, 2> field{
        {k == 5 ? z_k : z[5], k == 6 ? z_k : z[6]}};
    if (k == 1) {
      side_of_fan(make_not_null(&fast), make_not_null(&eta),
                  make_not_null(&k_vec), make_not_null(&rotational),
                  make_not_null(&slow_jump), context, true, z_k, field);
    } else {
      rotational_front(make_not_null(&rotational), make_not_null(&slow_jump),
                       context, true, z[1], field, fan.right_fast,
                       fan.right_eta, fan.right_k);
    }
    const AuxiliaryState right_slow =
        jump_map(slow_jump, context.right_slow_speed, bx, z[2]);
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(result, i) =
          gsl::at(fan.left_slow, 1 + i) - gsl::at(right_slow, 1 + i);
    }
    result[3] = fan.left_slow[4] - right_slow[4];
    result[4] = fan.left_slow[5] - right_slow[5];
    result[5] = fan.residual[5];
    result[6] = closure_residual(right_slow, bx, gamma);
  }
  return result;
}

bool is_admissible(const SevenWaveFan& fan, const Context& context,
                   const Unknowns& z) {
  if (not std::all_of(z.begin(), z.end(), [](const double value) {
        return std::isfinite(value);
      })) {
    return false;
  }
  for (const AuxiliaryState* state :
       {&fan.left_fast, &fan.left_rotational, &fan.left_slow, &fan.right_slow,
        &fan.right_rotational, &fan.right_fast}) {
    const AuxiliaryState& x = *state;
    if (not std::all_of(x.begin(), x.end(), [](const double value) {
          return std::isfinite(value);
        })) {
      return false;
    }
    if (not(x[1] * x[1] + x[2] * x[2] + x[3] * x[3] < 1.0)) {
      return false;
    }
    if (not(x[0] > 0.0)) {
      return false;
    }
    if (not(x[6] > x[7])) {
      return false;
    }
  }
  // The fast and the rotational speeds coincide to round-off where the
  // transverse field vanishes (a rotational front of zero width): those two
  // orderings get a slack, the others are strict.
  const double left_fast = context.left_fast_speed;
  const double right_fast = context.right_fast_speed;
  return fan.left_rotational_speed >=
             left_fast -
                 fast_rotational_order_slack * (1.0 + std::abs(left_fast)) and
         context.left_slow_speed > fan.left_rotational_speed and
         fan.contact_speed > context.left_slow_speed and
         context.right_slow_speed > fan.contact_speed and
         fan.right_rotational_speed > context.right_slow_speed and
         right_fast >=
             fan.right_rotational_speed -
                 fast_rotational_order_slack * (1.0 + std::abs(right_fast));
}

bool states_are_physical(const SevenWaveFan& fan,
                         const double normal_magnetic_field) {
  const double bx = normal_magnetic_field;
  const std::array<const AuxiliaryState*, 6> states{
      {&fan.left_fast, &fan.left_rotational, &fan.left_slow, &fan.right_slow,
       &fan.right_rotational, &fan.right_fast}};
  // A quantity that is not a number fails.
  return std::all_of(
      states.begin(), states.end(), [&bx](const AuxiliaryState* state) {
        const AuxiliaryState& x = *state;
        const double v_squared = x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
        const double b_dot_v = x[1] * bx + x[2] * x[4] + x[3] * x[5];
        const double b_squared =
            (bx * bx + x[4] * x[4] + x[5] * x[5]) * (1.0 - v_squared) +
            b_dot_v * b_dot_v;
        return x[7] - 0.5 * b_squared > 0.0 and x[6] - b_squared > 0.0;
      });
}

void scales(const gsl::not_null<std::array<double, 7>*> row,
            const gsl::not_null<std::array<double, 7>*> column,
            const gsl::not_null<SevenWaveFan*> fan, const Context& context,
            const Unknowns& seed) {
  double field_scale = std::max(std::max(std::abs(seed[3]), std::abs(seed[4])),
                                std::max(std::abs(seed[5]), std::abs(seed[6])));
  const double pressure_scale = std::abs(seed[0]);
  const double velocity_scale =
      context.right_fast_speed - context.left_fast_speed;
  field_scale = std::max(field_scale, std::abs(context.normal_magnetic_field));
  field_scale = std::max(field_scale, std::sqrt(pressure_scale));
  *fan = evaluate_fan(seed, context);
  const double closure_scale = std::max(
      pressure_scale, closure_scale_floor * std::abs(fan->left_slow[6]));
  *row = {{velocity_scale, velocity_scale, velocity_scale, field_scale,
           field_scale, closure_scale, closure_scale}};
  *column = {{pressure_scale, pressure_scale, pressure_scale, field_scale,
              field_scale, field_scale, field_scale}};
}

bool newton(const gsl::not_null<Unknowns*> z_ptr,
            const gsl::not_null<SevenWaveFan*> fan,
            const gsl::not_null<size_t*> steps, const Context& context,
            const std::array<double, 7>& row,
            const std::array<double, 7>& column) {
  Unknowns& z = *z_ptr;
  // The fan at z is `*current`; a trial's fan is evaluated into `*trial`, and
  // an accepted trial becomes the current one by a swap of the two pointers.
  SevenWaveFan buffer{};
  SevenWaveFan* current = fan.get();
  SevenWaveFan* trial = &buffer;
  const auto finish = [&fan, &current](const bool converged) {
    if (current != fan.get()) {
      *fan = *current;
    }
    return converged;
  };
  std::array<double, 7> r{};
  double norm = 0.0;
  *steps = 0;
  if (not scaled_residual(make_not_null(&r), make_not_null(&norm), *current,
                          row)) {
    return false;
  }
  if (not is_admissible(*current, context, z)) {
    return false;
  }
  if (norm < newton_tolerance) {
    return true;
  }
  Matrix jacobian{};
  Matrix a{};
  std::array<double, 7> rhs{};
  std::array<double, 7> scaled_step{};
  std::array<double, 7> step{};
  Unknowns trial_z{};
  std::array<double, 7> trial_r{};
  double trial_norm = 0.0;
  // A line search along `step`: true if a trial is accepted.
  const auto line_search = [&](const size_t halvings) {
    double length = 1.0;
    for (size_t m = 0; m < halvings; ++m) {
      for (size_t i = 0; i < 7; ++i) {
        gsl::at(trial_z, i) = gsl::at(z, i) + length * gsl::at(step, i);
      }
      *trial = evaluate_fan(trial_z, context);
      if (scaled_residual(make_not_null(&trial_r), make_not_null(&trial_norm),
                          *trial, row) and
          is_admissible(*trial, context, trial_z) and
          trial_norm < (1.0 - sufficient_decrease * length) * norm) {
        return true;
      }
      length *= 0.5;
    }
    return false;
  };
  for (size_t iteration = 0; iteration < max_newton_steps; ++iteration) {
    // The Jacobian of the scaled residuals by forward differences; each
    // column evaluates only the part of the fan its unknown feeds.
    std::array<double, 7> residual_at_z{};
    for (size_t i = 0; i < 7; ++i) {
      gsl::at(residual_at_z, i) = gsl::at(r, i) * gsl::at(row, i);
    }
    for (size_t k = 0; k < 7; ++k) {
      const std::array<double, 7> perturbed =
          residual_column(context, z, *current, k,
                          gsl::at(z, k) + jacobian_step * gsl::at(column, k));
      for (size_t j = 0; j < 7; ++j) {
        double& entry = gsl::at(gsl::at(jacobian, j), k);
        entry = (gsl::at(perturbed, j) - gsl::at(residual_at_z, j)) /
                jacobian_step / gsl::at(row, j);
        if (not std::isfinite(entry)) {
          entry = 0.0;
        }
      }
    }

    // The Newton step
    for (size_t j = 0; j < 7; ++j) {
      gsl::at(rhs, j) = -gsl::at(r, j);
      gsl::at(a, j) = gsl::at(jacobian, j);
    }
    bool accepted = false;
    if (solve_linear_system(make_not_null(&scaled_step), make_not_null(&a),
                            make_not_null(&rhs))) {
      for (size_t i = 0; i < 7; ++i) {
        gsl::at(step, i) = gsl::at(scaled_step, i) * gsl::at(column, i);
      }
      accepted = line_search(newton_halvings);
    }

    // Levenberg-Marquardt steps
    if (not accepted) {
      double frobenius_squared = 0.0;
      for (size_t j = 0; j < 7; ++j) {
        for (size_t k = 0; k < 7; ++k) {
          frobenius_squared += gsl::at(gsl::at(jacobian, j), k) *
                               gsl::at(gsl::at(jacobian, j), k);
        }
      }
      for (size_t q = 0;
           q < levenberg_marquardt_damping.size() and not accepted; ++q) {
        const double mu =
            gsl::at(levenberg_marquardt_damping, q) * frobenius_squared;
        for (size_t j = 0; j < 7; ++j) {
          gsl::at(rhs, j) = 0.0;
          for (size_t k = 0; k < 7; ++k) {
            double sum = 0.0;
            for (size_t i = 0; i < 7; ++i) {
              sum += gsl::at(gsl::at(jacobian, i), j) *
                     gsl::at(gsl::at(jacobian, i), k);
            }
            gsl::at(gsl::at(a, j), k) = sum + (j == k ? mu : 0.0);
          }
          for (size_t k = 0; k < 7; ++k) {
            gsl::at(rhs, j) -= gsl::at(gsl::at(jacobian, k), j) * gsl::at(r, k);
          }
        }
        if (not solve_linear_system(make_not_null(&scaled_step),
                                    make_not_null(&a), make_not_null(&rhs))) {
          continue;
        }
        for (size_t i = 0; i < 7; ++i) {
          gsl::at(step, i) = gsl::at(scaled_step, i) * gsl::at(column, i);
        }
        accepted = line_search(levenberg_marquardt_halvings);
      }
    }

    ++*steps;
    if (not accepted) {
      return finish(false);
    }
    z = trial_z;
    r = trial_r;
    std::swap(current, trial);
    norm = trial_norm;
    if (norm < newton_tolerance) {
      return finish(true);
    }
  }
  return finish(false);
}

void clamp_slow_speeds(const gsl::not_null<double*> left_slow_speed,
                       const gsl::not_null<double*> right_slow_speed,
                       const double left_rotational_speed,
                       const double contact_speed,
                       const double right_rotational_speed) {
  const double sa_left = left_rotational_speed;
  const double sc = contact_speed;
  const double sa_right = right_rotational_speed;
  double a = sa_left + slow_speed_margin * (sc - sa_left);
  double b = sc - slow_speed_margin * (sc - sa_left);
  *left_slow_speed =
      std::min(std::max(*left_slow_speed, std::min(a, b)), std::max(a, b));
  a = sc + slow_speed_margin * (sa_right - sc);
  b = sa_right - slow_speed_margin * (sa_right - sc);
  *right_slow_speed =
      std::min(std::max(*right_slow_speed, std::min(a, b)), std::max(a, b));
}

srmhd::StateVector sample_fan(const SevenWaveFan& fan, const Context& context) {
  const double bx = context.normal_magnetic_field;
  const double w = context.ray_speed;
  const srmhd::StateVector u_fast_left =
      auxiliary_state_vector(fan.left_fast, bx);
  const srmhd::StateVector u_rotational_left =
      auxiliary_state_vector(fan.left_rotational, bx);
  const srmhd::StateVector u_slow_left =
      auxiliary_state_vector(fan.left_slow, bx);
  const srmhd::StateVector u_slow_right =
      auxiliary_state_vector(fan.right_slow, bx);
  const srmhd::StateVector u_rotational_right =
      auxiliary_state_vector(fan.right_rotational, bx);
  const srmhd::StateVector u_fast_right =
      auxiliary_state_vector(fan.right_fast, bx);
  srmhd::StateVector f_fast_left{};
  srmhd::StateVector f_rotational_left{};
  srmhd::StateVector f_slow_left{};
  srmhd::StateVector f_fast_right{};
  srmhd::StateVector f_rotational_right{};
  srmhd::StateVector f_slow_right{};
  for (size_t i = 0; i < srmhd::number_of_components; ++i) {
    gsl::at(f_fast_left, i) =
        gsl::at(context.left_flux, i) +
        context.left_fast_speed *
            (gsl::at(u_fast_left, i) - gsl::at(context.left_state, i));
    gsl::at(f_rotational_left, i) =
        gsl::at(f_fast_left, i) +
        fan.left_rotational_speed *
            (gsl::at(u_rotational_left, i) - gsl::at(u_fast_left, i));
    gsl::at(f_slow_left, i) =
        gsl::at(f_rotational_left, i) +
        context.left_slow_speed *
            (gsl::at(u_slow_left, i) - gsl::at(u_rotational_left, i));
    gsl::at(f_fast_right, i) =
        gsl::at(context.right_flux, i) +
        context.right_fast_speed *
            (gsl::at(u_fast_right, i) - gsl::at(context.right_state, i));
    gsl::at(f_rotational_right, i) =
        gsl::at(f_fast_right, i) +
        fan.right_rotational_speed *
            (gsl::at(u_rotational_right, i) - gsl::at(u_fast_right, i));
    gsl::at(f_slow_right, i) =
        gsl::at(f_rotational_right, i) +
        context.right_slow_speed *
            (gsl::at(u_slow_right, i) - gsl::at(u_rotational_right, i));
  }
  const srmhd::StateVector* flux = nullptr;
  const srmhd::StateVector* state = nullptr;
  if (context.left_fast_speed >= w) {
    flux = &context.left_flux;
    state = &context.left_state;
  } else if (context.right_fast_speed <= w) {
    flux = &context.right_flux;
    state = &context.right_state;
  } else if (fan.left_rotational_speed >= w) {
    flux = &f_fast_left;
    state = &u_fast_left;
  } else if (fan.right_rotational_speed <= w) {
    flux = &f_fast_right;
    state = &u_fast_right;
  } else if (context.left_slow_speed >= w) {
    flux = &f_rotational_left;
    state = &u_rotational_left;
  } else if (context.right_slow_speed <= w) {
    flux = &f_rotational_right;
    state = &u_rotational_right;
  } else if (fan.contact_speed >= w) {
    flux = &f_slow_left;
    state = &u_slow_left;
  } else {
    flux = &f_slow_right;
    state = &u_slow_right;
  }
  srmhd::StateVector result = *flux;
  if (w != 0.0) {
    for (size_t i = 0; i < srmhd::number_of_components; ++i) {
      gsl::at(result, i) -= w * gsl::at(*state, i);
    }
  }
  return result;
}

SevenWaveOutcome solve_seven_wave_fan(
    const gsl::not_null<srmhd::StateVector*> flux,
    const gsl::not_null<size_t*> steps, const Context& context,
    const Unknowns& seed, const double left_rotational_speed,
    const double contact_speed, const double right_rotational_speed) {
  Context local = context;
  std::array<double, 7> row{};
  std::array<double, 7> column{};
  SevenWaveFan fan{};
  size_t newton_steps = 0;
  scales(make_not_null(&row), make_not_null(&column), make_not_null(&fan),
         local, seed);
  Unknowns z = seed;
  const bool converged =
      newton(make_not_null(&z), make_not_null(&fan),
             make_not_null(&newton_steps), local, row, column);
  *steps += newton_steps;
  if (converged) {
    if (not states_are_physical(fan, local.normal_magnetic_field)) {
      return SevenWaveOutcome::Failed;
    }
    *flux = sample_fan(fan, local);
    return SevenWaveOutcome::Converged;
  }

  // The continuation in the slow speeds, from the middles of their intervals
  const double target_left = context.left_slow_speed;
  const double target_right = context.right_slow_speed;
  const double start_left =
      left_rotational_speed + 0.5 * (contact_speed - left_rotational_speed);
  const double start_right =
      right_rotational_speed - 0.5 * (right_rotational_speed - contact_speed);
  z = seed;
  SevenWaveFan best{};
  double best_left = 0.0;
  double best_right = 0.0;
  bool have_root = false;
  SevenWaveOutcome outcome = SevenWaveOutcome::Failed;
  for (size_t s = 0; s <= continuation_steps; ++s) {
    const double t =
        static_cast<double>(s) / static_cast<double>(continuation_steps);
    local.left_slow_speed = (1.0 - t) * start_left + t * target_left;
    local.right_slow_speed = (1.0 - t) * start_right + t * target_right;
    fan = evaluate_fan(z, local);
    const bool step_converged =
        newton(make_not_null(&z), make_not_null(&fan),
               make_not_null(&newton_steps), local, row, column);
    *steps += newton_steps;
    if (not step_converged) {
      break;
    }
    best = fan;
    best_left = local.left_slow_speed;
    best_right = local.right_slow_speed;
    have_root = true;
    outcome = s == continuation_steps ? SevenWaveOutcome::Converged
                                      : SevenWaveOutcome::Partial;
  }
  if (not(have_root and
          states_are_physical(best, context.normal_magnetic_field))) {
    return SevenWaveOutcome::Failed;
  }
  local.left_slow_speed = best_left;
  local.right_slow_speed = best_right;
  *flux = sample_fan(best, local);
  return outcome;
}

bool takes_field_aligned_branch(const srmhd::PrimitiveState& left,
                                const srmhd::PrimitiveState& right,
                                const double normal_magnetic_field,
                                const double tolerance,
                                const double pressure_tolerance) {
  const double bn = std::abs(normal_magnetic_field);
  if (not(bn > 0.0)) {
    return false;
  }
  for (const srmhd::PrimitiveState* side : {&left, &right}) {
    const auto& b = side->transverse_magnetic_field;
    const double bt = std::sqrt(b[0] * b[0] + b[1] * b[1]);
    if (bt > tolerance * bn or
        0.5 * bt * bt > pressure_tolerance * side->pressure) {
      return false;
    }
  }
  // The transverse velocity is bounded too: through F(B^t) = B^t v^n -
  // B^n v^t it drives the rotational waves, which the branch does not
  // resolve.
  for (const srmhd::PrimitiveState* side : {&left, &right}) {
    const auto& v = side->velocity;
    const double vt2 = v[1] * v[1] + v[2] * v[2];
    if (0.5 * bn * bn * vt2 > pressure_tolerance * side->pressure) {
      return false;
    }
  }
  // The fast and the rotational waves coincide where v_A > c_s.
  const auto alfven_exceeds_sound = [&bn](const srmhd::PrimitiveState& side) {
    const double enthalpy_density =
        side.rest_mass_density * (1.0 + side.specific_internal_energy) +
        side.pressure;
    const double va2 = bn * bn / (enthalpy_density + bn * bn);
    return va2 > side.sound_speed_squared;
  };
  return alfven_exceeds_sound(left) and alfven_exceeds_sound(right);
}

std::optional<srmhd::StateVector> field_aligned_flux(
    const srmhd::PrimitiveState& left, const srmhd::PrimitiveState& right,
    const srmhd::StateVector& left_state, const srmhd::StateVector& left_flux,
    const srmhd::StateVector& right_state, const srmhd::StateVector& right_flux,
    const double left_speed, const double right_speed,
    const double normal_magnetic_field, const double ray_speed) {
  const double w = ray_speed;
  const double bconst = 0.5 * normal_magnetic_field * normal_magnetic_field;
  const double cs_left = std::sqrt(left.sound_speed_squared);
  const double cs_right = std::sqrt(right.sound_speed_squared);
  const double vn_left = left.velocity[0];
  const double vn_right = right.velocity[0];
  const double ss_left =
      std::min((vn_left - cs_left) / (1.0 - vn_left * cs_left),
               (vn_right - cs_right) / (1.0 - vn_right * cs_right));
  const double ss_right =
      std::max((vn_left + cs_left) / (1.0 + vn_left * cs_left),
               (vn_right + cs_right) / (1.0 + vn_right * cs_right));

  // The hydrodynamic variables (D, S_n, E - (B^n)^2 / 2) and their fluxes
  const std::array<double, 3> u_left{{left_state[srmhd::density_index],
                                      left_state[srmhd::normal_momentum_index],
                                      left_state[srmhd::energy_index] +
                                          left_state[srmhd::density_index] -
                                          bconst}};
  const std::array<double, 3> u_right{
      {right_state[srmhd::density_index],
       right_state[srmhd::normal_momentum_index],
       right_state[srmhd::energy_index] + right_state[srmhd::density_index] -
           bconst}};
  const std::array<double, 3> f_left{
      {left_flux[srmhd::density_index],
       left_flux[srmhd::normal_momentum_index] + bconst,
       left_flux[srmhd::energy_index] + left_flux[srmhd::density_index]}};
  const std::array<double, 3> f_right{
      {right_flux[srmhd::density_index],
       right_flux[srmhd::normal_momentum_index] + bconst,
       right_flux[srmhd::energy_index] + right_flux[srmhd::density_index]}};
  std::array<double, 3> u_hll{};
  std::array<double, 3> f_hll{};
  std::array<double, 3> r_left{};
  std::array<double, 3> r_right{};
  const double inverse_width = 1.0 / (ss_right - ss_left);
  for (size_t k = 0; k < 3; ++k) {
    gsl::at(u_hll, k) =
        (ss_right * gsl::at(u_right, k) - ss_left * gsl::at(u_left, k) +
         gsl::at(f_left, k) - gsl::at(f_right, k)) *
        inverse_width;
    gsl::at(f_hll, k) =
        (ss_right * gsl::at(f_left, k) - ss_left * gsl::at(f_right, k) +
         ss_left * ss_right * (gsl::at(u_right, k) - gsl::at(u_left, k))) *
        inverse_width;
    gsl::at(r_left, k) = ss_left * gsl::at(u_left, k) - gsl::at(f_left, k);
    gsl::at(r_right, k) = ss_right * gsl::at(u_right, k) - gsl::at(f_right, k);
  }
  // The HLL state and flux between the outer speeds. The transverse
  // components take this flux, and the transverse field and its flux give
  // Delta*(lambda) = c0 + c1 lambda + c0 lambda^2, which is exactly zero where
  // B^t = v^t = 0 on both sides.
  const srmhd::StateVector hll_state = srmhd::hll_state(
      left_state, left_flux, right_state, right_flux, left_speed, right_speed);
  const srmhd::StateVector hll_flux = srmhd::hll_flux(
      left_state, left_flux, right_state, right_flux, left_speed, right_speed);
  const double field_1 = hll_state[srmhd::first_transverse_field_index];
  const double field_2 = hll_state[srmhd::second_transverse_field_index];
  const double field_flux_1 = hll_flux[srmhd::first_transverse_field_index];
  const double field_flux_2 = hll_flux[srmhd::second_transverse_field_index];
  const double c0 = -(field_flux_1 * field_1 + field_flux_2 * field_2);
  const double c1 = field_1 * field_1 + field_2 * field_2 +
                    field_flux_1 * field_flux_1 + field_flux_2 * field_flux_2;

  // The contact speed, the root of the quadratic that lies inside the light
  // cone, written so that it does not cancel where a is small; there it
  // tends to the root -c / b of the linear equation. Without a real root
  // strictly between the acoustic speeds the face does not take the branch;
  // isfinite comes first, so that no comparison meets a NaN.
  const double a = f_hll[2] + c0;
  const double b = -(u_hll[2] + f_hll[1] - c1);
  const double c = u_hll[1] + c0;
  const double discriminant = b * b - 4.0 * a * c;
  if (not std::isfinite(discriminant) or discriminant < 0.0) {
    return std::nullopt;
  }
  const double lambda = 2.0 * c / (-b + std::sqrt(discriminant));
  if (not std::isfinite(lambda) or lambda <= ss_left or lambda >= ss_right) {
    return std::nullopt;
  }
  const double delta_star = c0 + c1 * lambda + c0 * lambda * lambda;
  // The pressure at the contact, the mean of what its two sides give
  const double star_pressure =
      0.5 * ((r_left[1] - r_left[2] * lambda + ss_left * delta_star) /
                 (ss_left * lambda - 1.0) +
             (r_right[1] - r_right[2] * lambda + ss_right * delta_star) /
                 (ss_right * lambda - 1.0));

  // The star state of a side from the jump conditions across its acoustic
  // wave, with the energy flux S_n = (E' + p) lambda - Delta* of the star
  // region, so that each component divides by the acoustic speed minus the
  // contact speed and none by the acoustic speed alone, which can vanish.
  std::array<double, 3> u_star{};
  std::array<double, 3> f_star{};
  if (ss_left >= w) {
    u_star = u_left;
    f_star = f_left;
  } else if (lambda >= w) {
    u_star[0] = r_left[0] / (ss_left - lambda);
    u_star[1] = (r_left[1] + star_pressure) / (ss_left - lambda);
    u_star[2] =
        (r_left[2] + star_pressure * lambda - delta_star) / (ss_left - lambda);
    for (size_t k = 0; k < 3; ++k) {
      gsl::at(f_star, k) = gsl::at(f_left, k) +
                           ss_left * (gsl::at(u_star, k) - gsl::at(u_left, k));
    }
  } else if (ss_right > w) {
    u_star[0] = r_right[0] / (ss_right - lambda);
    u_star[1] = (r_right[1] + star_pressure) / (ss_right - lambda);
    u_star[2] = (r_right[2] + star_pressure * lambda - delta_star) /
                (ss_right - lambda);
    for (size_t k = 0; k < 3; ++k) {
      gsl::at(f_star, k) =
          gsl::at(f_right, k) +
          ss_right * (gsl::at(u_star, k) - gsl::at(u_right, k));
    }
  } else {
    u_star = u_right;
    f_star = f_right;
  }

  // The transverse components take the HLL flux between the outer speeds.
  srmhd::StateVector result = srmhd::flux_on_ray(hll_state, hll_flux, w);
  // The magnetic constant restored: the normal momentum flux of the magnetic
  // field is that of the hydrodynamic variables minus (B^n)^2 / 2, and tau
  // takes out the rest mass.
  result[srmhd::density_index] = f_star[0] - w * u_star[0];
  result[srmhd::normal_momentum_index] = f_star[1] - bconst - w * u_star[1];
  result[srmhd::energy_index] =
      f_star[2] - f_star[0] - w * (u_star[2] + bconst - u_star[0]);
  return result;
}

Result hllx_flux(const gsl::not_null<srmhd::StateVector*> flux,
                 const srmhd::PrimitiveState& left,
                 const srmhd::PrimitiveState& right,
                 const double normal_magnetic_field,
                 const double adiabatic_index, const double ray_speed) {
  const double bn = normal_magnetic_field;
  // The steps of hlld::hlld_flux up to the HLL fan.
  srmhd::StateVector left_state{};
  srmhd::StateVector left_flux{};
  srmhd::StateVector right_state{};
  srmhd::StateVector right_flux{};
  const double left_total_pressure = srmhd::state_and_flux(
      make_not_null(&left_state), make_not_null(&left_flux), left, bn);
  const double right_total_pressure = srmhd::state_and_flux(
      make_not_null(&right_state), make_not_null(&right_flux), right, bn);
  double left_speed = -1.0;
  double right_speed = 1.0;
  const auto left_bounds = srmhd::fast_speed_bounds(left, bn);
  const auto right_bounds = srmhd::fast_speed_bounds(right, bn);
  if (left_bounds.has_value() and right_bounds.has_value()) {
    left_speed = std::min((*left_bounds)[0], (*right_bounds)[0]);
    right_speed = std::max((*left_bounds)[1], (*right_bounds)[1]);
  }
  if (left_speed >= ray_speed) {
    *flux = srmhd::flux_on_ray(left_state, left_flux, ray_speed);
    return {Outcome::Supersonic, 0};
  }
  if (right_speed <= ray_speed) {
    *flux = srmhd::flux_on_ray(right_state, right_flux, ray_speed);
    return {Outcome::Supersonic, 0};
  }
  const srmhd::StateVector hll_state = srmhd::hll_state(
      left_state, left_flux, right_state, right_flux, left_speed, right_speed);
  const srmhd::StateVector hll_flux = srmhd::hll_flux(
      left_state, left_flux, right_state, right_flux, left_speed, right_speed);
  const auto aligned_flux = [&]() {
    return field_aligned_flux(left, right, left_state, left_flux, right_state,
                              right_flux, left_speed, right_speed, bn,
                              ray_speed);
  };

  // The field-aligned branch. A face whose contact speed fails the check of
  // field_aligned_flux goes on as one outside the gates, here and below.
  if (takes_field_aligned_branch(left, right, bn, field_aligned_tolerance,
                                 field_aligned_pressure_tolerance)) {
    const auto branch_flux = aligned_flux();
    if (branch_flux.has_value()) {
      *flux = *branch_flux;
      return {Outcome::FieldAligned, 0};
    }
  }

  // The HLLD fan, as hlld::hlld_flux finds it
  size_t evaluations = 0;
  bool from_quadratic = false;
  const auto seed = hlld::seed_pressure(
      make_not_null(&from_quadratic), hll_state, hll_flux, bn,
      left_total_pressure, right_total_pressure, adiabatic_index);
  std::optional<hlld::Fan> fan{};
  srmhd::StateVector five_wave_flux{};
  bool have_fan = false;
  if (seed.has_value()) {
    const hlld::JumpVector left_jump =
        hlld::jump_vector(left_state, left_flux, left_speed);
    const hlld::JumpVector right_jump =
        hlld::jump_vector(right_state, right_flux, right_speed);
    fan = hlld::find_root(make_not_null(&evaluations), left_jump, right_jump,
                          left_speed, right_speed, bn, *seed);
    if (fan.has_value() and
        hlld::fast_wave_states_are_physical(*fan, left_jump, right_jump,
                                            left_speed, right_speed, bn)) {
      five_wave_flux =
          hlld::sample_fan(*fan, left_state, left_flux, right_state, right_flux,
                           left_speed, right_speed, bn, ray_speed);
      have_fan = std::all_of(five_wave_flux.begin(), five_wave_flux.end(),
                             [](const double f) { return std::isfinite(f); });
    }
  }
  if (not have_fan) {
    if (takes_field_aligned_branch(left, right, bn,
                                   fallback_field_aligned_tolerance,
                                   fallback_field_aligned_pressure_tolerance)) {
      const auto branch_flux = aligned_flux();
      if (branch_flux.has_value()) {
        *flux = *branch_flux;
        return {Outcome::FieldAlignedFallback, 0};
      }
    }
    *flux = srmhd::flux_on_ray(hll_state, hll_flux, ray_speed);
    return {Outcome::Hll, 0};
  }
  if (from_quadratic) {
    *flux = five_wave_flux;
    return {Outcome::FanFromQuadraticSeed, 0};
  }

  // The seven-wave fan
  const auto left_speeds = srmhd::magnetosonic_speeds(left, bn);
  const auto right_speeds = srmhd::magnetosonic_speeds(right, bn);
  if (not(left_speeds.has_value() and right_speeds.has_value())) {
    *flux = five_wave_flux;
    return {Outcome::FiveWave, 0};
  }
  Context context{};
  context.left_state = with_rest_mass_energy(left_state);
  context.right_state = with_rest_mass_energy(right_state);
  context.left_flux = with_rest_mass_energy(left_flux);
  context.right_flux = with_rest_mass_energy(right_flux);
  for (size_t i = 0; i < srmhd::number_of_components; ++i) {
    gsl::at(context.left_jump, i) =
        left_speed * gsl::at(context.left_state, i) -
        gsl::at(context.left_flux, i);
    gsl::at(context.right_jump, i) =
        right_speed * gsl::at(context.right_state, i) -
        gsl::at(context.right_flux, i);
  }
  context.left_fast_speed = left_speed;
  context.right_fast_speed = right_speed;
  context.left_slow_speed = 0.5 * ((*left_speeds)[1] + (*right_speeds)[1]);
  context.right_slow_speed = 0.5 * ((*left_speeds)[2] + (*right_speeds)[2]);
  context.normal_magnetic_field = bn;
  context.adiabatic_index = adiabatic_index;
  context.ray_speed = ray_speed;
  const double left_rotational_speed = fan->left.k[0];
  const double right_rotational_speed = fan->right.k[0];
  const double contact_speed = fan->contact_speed;
  clamp_slow_speeds(make_not_null(&context.left_slow_speed),
                    make_not_null(&context.right_slow_speed),
                    left_rotational_speed, contact_speed,
                    right_rotational_speed);
  const double p = fan->total_pressure;
  const double contact_field_1 =
      fan->contact_field[1] / fan->rotational_speed_difference;
  const double contact_field_2 =
      fan->contact_field[2] / fan->rotational_speed_difference;
  const Unknowns seven_wave_seed{{p, p, p, contact_field_1, contact_field_2,
                                  contact_field_1, contact_field_2}};
  srmhd::StateVector seven_wave_flux{};
  size_t newton_steps = 0;
  const SevenWaveOutcome seven_wave = solve_seven_wave_fan(
      make_not_null(&seven_wave_flux), make_not_null(&newton_steps), context,
      seven_wave_seed, left_rotational_speed, contact_speed,
      right_rotational_speed);
  if (seven_wave != SevenWaveOutcome::Failed) {
    *flux = seven_wave_flux;
    (*flux)[srmhd::energy_index] = seven_wave_flux[srmhd::energy_index] -
                                   seven_wave_flux[srmhd::density_index];
    return {seven_wave == SevenWaveOutcome::Converged
                ? Outcome::SevenWave
                : Outcome::SevenWavePartial,
            newton_steps};
  }
  if (takes_field_aligned_branch(left, right, bn,
                                 fallback_field_aligned_tolerance,
                                 fallback_field_aligned_pressure_tolerance)) {
    const auto branch_flux = aligned_flux();
    if (branch_flux.has_value()) {
      *flux = *branch_flux;
      return {Outcome::FieldAlignedFallback, newton_steps};
    }
  }
  *flux = five_wave_flux;
  return {Outcome::FiveWave, newton_steps};
}
}  // namespace grmhd::ValenciaDivClean::BoundaryCorrections::HllxKernel_detail
