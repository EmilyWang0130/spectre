// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <random>

#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/HlldKernel.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/HllxKernel.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/SpecialRelativisticMhd.hpp"
#include "Framework/TestHelpers.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/ErrorHandling/FloatingPointExceptions.hpp"
#include "Utilities/Gsl.hpp"

namespace {
namespace srmhd = grmhd::ValenciaDivClean::SpecialRelativisticMhd_detail;
namespace hlld =
    grmhd::ValenciaDivClean::BoundaryCorrections::HlldKernel_detail;
namespace hllx =
    grmhd::ValenciaDivClean::BoundaryCorrections::HllxKernel_detail;

srmhd::PrimitiveState ideal_gas_state(
    const double rho, const double pressure,
    const std::array<double, 3>& velocity,
    const std::array<double, 2>& transverse_magnetic_field,
    const double adiabatic_index) {
  const double epsilon = pressure / ((adiabatic_index - 1.0) * rho);
  return {
      rho,      epsilon,
      pressure, adiabatic_index * pressure / (rho * (1.0 + epsilon) + pressure),
      velocity, transverse_magnetic_field};
}

// One face: two states, the normal field they share and the adiabatic index.
struct Face {
  srmhd::PrimitiveState left;
  srmhd::PrimitiveState right;
  double normal_magnetic_field;
  double adiabatic_index;
};

// A random face: a base state with p / rho between 0.01 and 1, speeds up to
// 0.5 and a field of `field_factor` times sqrt(p) times a number between 0.3
// and 2.3, and on each side every quantity moved by up to the fraction
// `jump`.
Face random_face(const gsl::not_null<std::mt19937*> generator,
                 const double jump, const double field_factor = 1.0) {
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::uniform_real_distribution<double> symmetric(-1.0, 1.0);
  const double adiabatic_index = unit(*generator) < 0.5 ? 4.0 / 3.0 : 5.0 / 3.0;
  const double rho = std::pow(10.0, -1.0 + 2.0 * unit(*generator));
  const double pressure = rho * std::pow(10.0, -2.0 + 2.0 * unit(*generator));
  const double field_scale =
      field_factor * std::sqrt(pressure) * (0.3 + 2.0 * unit(*generator));
  const std::array<double, 3> velocity{{0.5 * symmetric(*generator),
                                        0.3 * symmetric(*generator),
                                        0.3 * symmetric(*generator)}};
  const std::array<double, 2> field{{field_scale * symmetric(*generator),
                                     field_scale * symmetric(*generator)}};
  const auto side = [&]() {
    std::array<double, 3> v = velocity;
    for (auto& component : v) {
      component += 0.3 * jump * symmetric(*generator);
    }
    std::array<double, 2> b = field;
    for (auto& component : b) {
      component += field_scale * jump * symmetric(*generator);
    }
    return ideal_gas_state(rho * (1.0 + jump * symmetric(*generator)),
                           pressure * (1.0 + jump * symmetric(*generator)), v,
                           b, adiabatic_index);
  };
  const double sign = unit(*generator) < 0.5 ? -1.0 : 1.0;
  return {side(), side(), sign * field_scale * (0.3 + unit(*generator)),
          adiabatic_index};
}

double largest_magnitude(const srmhd::StateVector& a,
                         const srmhd::StateVector& b) {
  double result = 0.0;
  for (size_t i = 0; i < srmhd::number_of_components; ++i) {
    result =
        std::max({result, std::abs(gsl::at(a, i)), std::abs(gsl::at(b, i))});
  }
  return result;
}

// The state vector and the flux of a primitive state, with the energy E.
void state_and_flux_with_energy(const gsl::not_null<srmhd::StateVector*> state,
                                const gsl::not_null<srmhd::StateVector*> flux,
                                const srmhd::PrimitiveState& primitives,
                                const double normal_magnetic_field) {
  srmhd::state_and_flux(state, flux, primitives, normal_magnetic_field);
  (*state)[srmhd::energy_index] += (*state)[srmhd::density_index];
  (*flux)[srmhd::energy_index] += (*flux)[srmhd::density_index];
}

// The auxiliary state of a primitive state.
hllx::AuxiliaryState auxiliary_state(const srmhd::PrimitiveState& primitives,
                                     const double normal_magnetic_field) {
  const auto& v = primitives.velocity;
  const auto& bt = primitives.transverse_magnetic_field;
  const double v_squared = square(v[0]) + square(v[1]) + square(v[2]);
  const double b_dot_v =
      normal_magnetic_field * v[0] + bt[0] * v[1] + bt[1] * v[2];
  const double b_squared =
      (square(normal_magnetic_field) + square(bt[0]) + square(bt[1])) *
          (1.0 - v_squared) +
      square(b_dot_v);
  const double enthalpy_density =
      primitives.rest_mass_density *
          (1.0 + primitives.specific_internal_energy) +
      primitives.pressure;
  return {{primitives.rest_mass_density / std::sqrt(1.0 - v_squared), v[0],
           v[1], v[2], bt[0], bt[1], enthalpy_density + b_squared,
           primitives.pressure + 0.5 * b_squared}};
}

// What hllx_flux hands the seven-wave stage at a face, built here from the
// same functions: the context with the slow speeds clamped, the seed, and
// the speeds of the HLLD fan's rotational waves and contact. Empty where the
// face does not reach the seven-wave stage.
struct SevenWaveProblem {
  hllx::Context context;
  hllx::Unknowns seed;
  double left_rotational_speed;
  double contact_speed;
  double right_rotational_speed;
};

std::optional<SevenWaveProblem> seven_wave_problem(const Face& face,
                                                   const double ray_speed) {
  const double bn = face.normal_magnetic_field;
  if (hllx::takes_field_aligned_branch(
          face.left, face.right, bn, hllx::field_aligned_tolerance,
          hllx::field_aligned_pressure_tolerance)) {
    return std::nullopt;
  }
  srmhd::StateVector left_state{};
  srmhd::StateVector left_flux{};
  srmhd::StateVector right_state{};
  srmhd::StateVector right_flux{};
  const double left_total_pressure = srmhd::state_and_flux(
      make_not_null(&left_state), make_not_null(&left_flux), face.left, bn);
  const double right_total_pressure = srmhd::state_and_flux(
      make_not_null(&right_state), make_not_null(&right_flux), face.right, bn);
  const auto left_fast = srmhd::fast_speed_bounds(face.left, bn);
  const auto right_fast = srmhd::fast_speed_bounds(face.right, bn);
  const auto left_speeds = srmhd::magnetosonic_speeds(face.left, bn);
  const auto right_speeds = srmhd::magnetosonic_speeds(face.right, bn);
  if (not(left_fast.has_value() and right_fast.has_value() and
          left_speeds.has_value() and right_speeds.has_value())) {
    return std::nullopt;
  }
  const double left_speed = std::min((*left_fast)[0], (*right_fast)[0]);
  const double right_speed = std::max((*left_fast)[1], (*right_fast)[1]);
  if (left_speed >= ray_speed or right_speed <= ray_speed) {
    return std::nullopt;
  }
  const auto hll_state = srmhd::hll_state(left_state, left_flux, right_state,
                                          right_flux, left_speed, right_speed);
  const auto hll_flux = srmhd::hll_flux(left_state, left_flux, right_state,
                                        right_flux, left_speed, right_speed);
  bool from_quadratic = false;
  const auto seed = hlld::seed_pressure(
      make_not_null(&from_quadratic), hll_state, hll_flux, bn,
      left_total_pressure, right_total_pressure, face.adiabatic_index);
  if (not seed.has_value() or from_quadratic) {
    return std::nullopt;
  }
  const auto left_jump = hlld::jump_vector(left_state, left_flux, left_speed);
  const auto right_jump =
      hlld::jump_vector(right_state, right_flux, right_speed);
  size_t evaluations = 0;
  const auto fan =
      hlld::find_root(make_not_null(&evaluations), left_jump, right_jump,
                      left_speed, right_speed, bn, *seed);
  if (not fan.has_value() or
      not hlld::fast_wave_states_are_physical(*fan, left_jump, right_jump,
                                              left_speed, right_speed, bn)) {
    return std::nullopt;
  }
  SevenWaveProblem problem{};
  hllx::Context& c = problem.context;
  state_and_flux_with_energy(make_not_null(&c.left_state),
                             make_not_null(&c.left_flux), face.left, bn);
  state_and_flux_with_energy(make_not_null(&c.right_state),
                             make_not_null(&c.right_flux), face.right, bn);
  for (size_t i = 0; i < srmhd::number_of_components; ++i) {
    gsl::at(c.left_jump, i) =
        left_speed * gsl::at(c.left_state, i) - gsl::at(c.left_flux, i);
    gsl::at(c.right_jump, i) =
        right_speed * gsl::at(c.right_state, i) - gsl::at(c.right_flux, i);
  }
  c.left_fast_speed = left_speed;
  c.right_fast_speed = right_speed;
  c.left_slow_speed = 0.5 * ((*left_speeds)[1] + (*right_speeds)[1]);
  c.right_slow_speed = 0.5 * ((*left_speeds)[2] + (*right_speeds)[2]);
  c.normal_magnetic_field = bn;
  c.adiabatic_index = face.adiabatic_index;
  c.ray_speed = ray_speed;
  problem.left_rotational_speed = fan->left.k[0];
  problem.right_rotational_speed = fan->right.k[0];
  problem.contact_speed = fan->contact_speed;
  hllx::clamp_slow_speeds(make_not_null(&c.left_slow_speed),
                          make_not_null(&c.right_slow_speed),
                          problem.left_rotational_speed, problem.contact_speed,
                          problem.right_rotational_speed);
  const double p = fan->total_pressure;
  const double b1 = fan->contact_field[1] / fan->rotational_speed_difference;
  const double b2 = fan->contact_field[2] / fan->rotational_speed_difference;
  problem.seed = {{p, p, p, b1, b2, b1, b2}};
  return problem;
}

// The state vector, the flux and the auxiliary state of a primitive state
// agree, the state is on the closure of its adiabatic index, and fronts of
// zero strength give back the state: the jump map at its own total pressure
// and the rotational velocity with its own field.
void test_region_maps(const gsl::not_null<std::mt19937*> generator) {
  for (size_t sample = 0; sample < 100; ++sample) {
    const Face face = random_face(generator, 0.0);
    const double bn = face.normal_magnetic_field;
    const hllx::AuxiliaryState x = auxiliary_state(face.left, bn);
    srmhd::StateVector state{};
    srmhd::StateVector flux{};
    state_and_flux_with_energy(make_not_null(&state), make_not_null(&flux),
                               face.left, bn);
    const double scale = largest_magnitude(state, flux);
    const Approx local_approx = Approx::custom().epsilon(1.0e-13).scale(scale);
    const srmhd::StateVector u = hllx::auxiliary_state_vector(x, bn);
    const srmhd::StateVector f = hllx::auxiliary_flux(x, bn);
    for (size_t i = 0; i < srmhd::number_of_components; ++i) {
      CAPTURE(i);
      CHECK(gsl::at(u, i) == local_approx(gsl::at(state, i)));
      CHECK(gsl::at(f, i) == local_approx(gsl::at(flux, i)));
    }
    CHECK(hllx::closure_residual(x, bn, face.adiabatic_index) ==
          Approx::custom().epsilon(1.0e-13).scale(x[6])(0.0));
    for (const double speed : {-0.95, -0.4, 0.3, 0.97}) {
      if (std::abs(speed - x[1]) < 0.1) {
        continue;
      }
      CAPTURE(speed);
      srmhd::StateVector jump{};
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        gsl::at(jump, i) = speed * gsl::at(u, i) - gsl::at(f, i);
      }
      const hllx::AuxiliaryState behind = hllx::jump_map(jump, speed, bn, x[7]);
      for (size_t i = 0; i < 8; ++i) {
        CAPTURE(i);
        CHECK(gsl::at(behind, i) ==
              Approx::custom().epsilon(1.0e-10).scale(
                  std::max(1.0, std::abs(gsl::at(x, i))))(gsl::at(x, i)));
      }
    }
    for (const double sign : {-1.0, 1.0}) {
      const double eta = sign * std::sqrt(x[6]);
      const auto k = hllx::k_vector(x, bn, eta);
      const auto v = hllx::rotational_velocity(k, eta, {{x[4], x[5]}}, bn);
      for (size_t i = 0; i < 3; ++i) {
        CHECK(gsl::at(v, i) == approx(gsl::at(x, 1 + i)));
      }
    }
  }
}

bool same_bits_or_both_nan(const double a, const double b) {
  return a == b or (std::isnan(a) and std::isnan(b));
}

// A column of the Jacobian evaluates part of the fan; it must give the
// residual of the whole fan at the changed unknowns bit for bit.
void test_residual_column(const gsl::not_null<std::mt19937*> generator) {
  const ScopedFpeState disable_fpes(false);
  std::uniform_real_distribution<double> symmetric(-1.0, 1.0);
  size_t faces = 0;
  for (size_t sample = 0; sample < 200 and faces < 25; ++sample) {
    const Face face = random_face(generator, 0.3);
    const auto problem = seven_wave_problem(face, 0.0);
    if (not problem.has_value()) {
      continue;
    }
    ++faces;
    for (size_t trial = 0; trial < 3; ++trial) {
      hllx::Unknowns z = problem->seed;
      for (double& component : z) {
        component *=
            1.0 + 0.02 * static_cast<double>(trial) * symmetric(*generator);
      }
      const hllx::SevenWaveFan fan = hllx::evaluate_fan(z, problem->context);
      for (size_t k = 0; k < 7; ++k) {
        CAPTURE(k);
        const double z_k = gsl::at(z, k) * (1.0 + 1.0e-7);
        hllx::Unknowns changed = z;
        gsl::at(changed, k) = z_k;
        const auto expected =
            hllx::evaluate_fan(changed, problem->context).residual;
        const auto column =
            hllx::residual_column(problem->context, z, fan, k, z_k);
        for (size_t j = 0; j < 7; ++j) {
          CAPTURE(j);
          CHECK(
              same_bits_or_both_nan(gsl::at(column, j), gsl::at(expected, j)));
        }
      }
    }
  }
  CHECK(faces == 25);
}

// Wherever HLLx keeps the HLLD solver's result, its flux is
// hlld::hlld_flux's bit for bit, and its seven-wave fans start from HLLD
// fans. Faces of every kind: small and large jumps, low beta, nearly aligned
// fields, a small normal field (the quadratic seed), moving rays.
void test_five_wave_part(const gsl::not_null<std::mt19937*> generator) {
  const ScopedFpeState disable_fpes(false);
  std::uniform_real_distribution<double> symmetric(-1.0, 1.0);
  std::array<size_t, 8> outcomes{};
  for (size_t sample = 0; sample < 400; ++sample) {
    CAPTURE(sample);
    const size_t kind = sample % 5;
    Face face =
        random_face(generator, kind == 0 ? 0.05 : 0.3, kind == 2 ? 30.0 : 1.0);
    if (kind == 4) {
      // B_n^2 / p below 0.01: the seed from the quadratic
      face.normal_magnetic_field *= 0.03;
    }
    if (kind == 3) {
      // A nearly aligned field. With a small transverse velocity too the
      // face takes the field-aligned branch; without, the fast and the
      // rotational waves nearly coincide in HLLD's fan.
      const bool small_velocity = (sample / 5) % 2 == 0;
      for (auto* side : {&face.left, &face.right}) {
        for (auto& b : side->transverse_magnetic_field) {
          b *= 1.0e-4;
        }
        if (small_velocity) {
          side->velocity[1] *= 1.0e-3;
          side->velocity[2] *= 1.0e-3;
        }
      }
      face.normal_magnetic_field *= 30.0;
    }
    const double ray_speed =
        sample % 3 == 0 ? 0.0 : 0.4 * symmetric(*generator);
    srmhd::StateVector flux{};
    const auto result = hllx::hllx_flux(make_not_null(&flux), face.left,
                                        face.right, face.normal_magnetic_field,
                                        face.adiabatic_index, ray_speed);
    srmhd::StateVector hlld_flux{};
    const auto hlld_result = hlld::hlld_flux(
        make_not_null(&hlld_flux), face.left, face.right,
        face.normal_magnetic_field, face.adiabatic_index, ray_speed);
    ++gsl::at(outcomes, static_cast<size_t>(result.outcome));
    switch (result.outcome) {
      case hllx::Outcome::Supersonic:
        CHECK(hlld_result.outcome == hlld::Outcome::Supersonic);
        CHECK(flux == hlld_flux);
        break;
      case hllx::Outcome::Hll:
        CHECK(hlld_result.outcome == hlld::Outcome::Hll);
        CHECK(flux == hlld_flux);
        break;
      case hllx::Outcome::FanFromQuadraticSeed:
        CHECK(hlld_result.outcome == hlld::Outcome::FanFromQuadraticSeed);
        CHECK(flux == hlld_flux);
        break;
      case hllx::Outcome::FiveWave:
        CHECK(hlld_result.outcome == hlld::Outcome::FiveWave);
        CHECK(flux == hlld_flux);
        break;
      case hllx::Outcome::SevenWave:
      case hllx::Outcome::SevenWavePartial:
        CHECK(hlld_result.outcome == hlld::Outcome::FiveWave);
        break;
      case hllx::Outcome::FieldAlignedFallback:
        CHECK((hlld_result.outcome == hlld::Outcome::Hll or
               hlld_result.outcome == hlld::Outcome::FiveWave));
        break;
      default:
        break;
    }
    CHECK(std::all_of(flux.begin(), flux.end(),
                      [](const double f) { return std::isfinite(f); }));
  }
  CAPTURE(outcomes);
  CHECK(outcomes[static_cast<size_t>(hllx::Outcome::Supersonic)] > 0);
  CHECK(outcomes[static_cast<size_t>(hllx::Outcome::FanFromQuadraticSeed)] > 0);
  CHECK(outcomes[static_cast<size_t>(hllx::Outcome::SevenWave)] > 50);
  CHECK(outcomes[static_cast<size_t>(hllx::Outcome::FieldAligned)] > 0);
}

// The relativistic HLLC flux of Mignone and Bodo (2005) on the hydrodynamic
// variables (D, S_n, E - (B^n)^2 / 2) of two field-aligned states, between
// the slow speeds, written with their star pressure p* = F_S - lambda F_E of
// the HLL fan and their star states, independently of the kernel's form,
// and the magnetic constant restored. Returns F - w U with tau.
srmhd::StateVector hydro_hllc(const srmhd::PrimitiveState& left,
                              const srmhd::PrimitiveState& right,
                              const double normal_magnetic_field,
                              const double ray_speed) {
  struct Hydro {
    std::array<double, 3> u;
    std::array<double, 3> f;
    double v;
    double p;
  };
  const auto hydro = [](const srmhd::PrimitiveState& s) {
    const double v = s.velocity[0];
    const double lorentz_squared = 1.0 / (1.0 - v * v);
    const double enthalpy_density =
        s.rest_mass_density * (1.0 + s.specific_internal_energy) + s.pressure;
    const double d = s.rest_mass_density * std::sqrt(lorentz_squared);
    const double m = enthalpy_density * lorentz_squared * v;
    const double e = enthalpy_density * lorentz_squared - s.pressure;
    return Hydro{{{d, m, e}}, {{d * v, m * v + s.pressure, m}}, v, s.pressure};
  };
  const Hydro l = hydro(left);
  const Hydro r = hydro(right);
  const auto speeds = [](const srmhd::PrimitiveState& s) {
    const double v = s.velocity[0];
    const double cs = std::sqrt(s.sound_speed_squared);
    return std::array<double, 2>{
        {(v - cs) / (1.0 - v * cs), (v + cs) / (1.0 + v * cs)}};
  };
  const double s_left = std::min(speeds(left)[0], speeds(right)[0]);
  const double s_right = std::max(speeds(left)[1], speeds(right)[1]);
  std::array<double, 3> u_hll{};
  std::array<double, 3> f_hll{};
  for (size_t k = 0; k < 3; ++k) {
    gsl::at(u_hll, k) = (s_right * gsl::at(r.u, k) - s_left * gsl::at(l.u, k) -
                         (gsl::at(r.f, k) - gsl::at(l.f, k))) /
                        (s_right - s_left);
    gsl::at(f_hll, k) =
        (s_right * gsl::at(l.f, k) - s_left * gsl::at(r.f, k) +
         s_right * s_left * (gsl::at(r.u, k) - gsl::at(l.u, k))) /
        (s_right - s_left);
  }
  // F_E lambda^2 - (E + F_S) lambda + S = 0, the root inside the light cone,
  // written so that it does not cancel
  const double b = u_hll[2] + f_hll[1];
  const double lambda =
      2.0 * u_hll[1] / (b + std::sqrt(b * b - 4.0 * f_hll[2] * u_hll[1]));
  const double star_pressure = f_hll[1] - lambda * f_hll[2];
  const auto star = [&lambda, &star_pressure](const Hydro& s,
                                              const double speed) {
    const double factor = 1.0 / (speed - lambda);
    return std::array<double, 3>{
        {s.u[0] * (speed - s.v) * factor,
         (s.u[1] * (speed - s.v) + star_pressure - s.p) * factor,
         (s.u[2] * (speed - s.v) + star_pressure * lambda - s.p * s.v) *
             factor}};
  };
  std::array<double, 3> u{};
  std::array<double, 3> f{};
  const auto from = [&u, &f](const Hydro& s, const std::array<double, 3>& star,
                             const double speed) {
    u = star;
    for (size_t k = 0; k < 3; ++k) {
      gsl::at(f, k) =
          gsl::at(s.f, k) + speed * (gsl::at(u, k) - gsl::at(s.u, k));
    }
  };
  if (s_left >= ray_speed) {
    u = l.u;
    f = l.f;
  } else if (lambda >= ray_speed) {
    from(l, star(l, s_left), s_left);
  } else if (s_right > ray_speed) {
    from(r, star(r, s_right), s_right);
  } else {
    u = r.u;
    f = r.f;
  }
  const double half_b_squared = 0.5 * square(normal_magnetic_field);
  srmhd::StateVector result{};
  result[srmhd::density_index] = f[0] - ray_speed * u[0];
  result[srmhd::normal_momentum_index] =
      f[1] - half_b_squared - ray_speed * u[1];
  result[srmhd::energy_index] =
      f[2] - f[0] - ray_speed * (u[2] + half_b_squared - u[0]);
  return result;
}

// A field-aligned face (B^t = v^t = 0) with v_A > c_s on both sides.
Face aligned_face(const gsl::not_null<std::mt19937*> generator) {
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::uniform_real_distribution<double> symmetric(-1.0, 1.0);
  const double adiabatic_index = unit(*generator) < 0.5 ? 4.0 / 3.0 : 5.0 / 3.0;
  const auto side = [&]() {
    const double rho = std::pow(10.0, -1.0 + 2.0 * unit(*generator));
    const double pressure = rho * std::pow(10.0, -2.0 + 2.0 * unit(*generator));
    return ideal_gas_state(rho, pressure,
                           {{0.5 * symmetric(*generator), 0.0, 0.0}},
                           {{0.0, 0.0}}, adiabatic_index);
  };
  Face face{side(), side(), 0.0, adiabatic_index};
  // v_A^2 = B^2 / (rho h + B^2) >= 0.9 on both sides
  const auto enthalpy_density = [](const srmhd::PrimitiveState& s) {
    return s.rest_mass_density * (1.0 + s.specific_internal_energy) +
           s.pressure;
  };
  const double sign = unit(*generator) < 0.5 ? -1.0 : 1.0;
  face.normal_magnetic_field =
      sign * std::sqrt((9.0 + unit(*generator)) *
                       std::max(enthalpy_density(face.left),
                                enthalpy_density(face.right)));
  return face;
}

// On a field-aligned face with v^t = 0, HLLx is the relativistic hydro
// HLLC with the slow speeds, on every ray inside the fan.
void test_field_aligned_branch(const gsl::not_null<std::mt19937*> generator) {
  const ScopedFpeState disable_fpes(false);
  size_t branch = 0;
  for (size_t sample = 0; sample < 100; ++sample) {
    CAPTURE(sample);
    const Face face = aligned_face(generator);
    for (const double ray_speed : {-0.6, -0.1, 0.0, 0.05, 0.3, 0.6}) {
      CAPTURE(ray_speed);
      srmhd::StateVector flux{};
      const auto result = hllx::hllx_flux(
          make_not_null(&flux), face.left, face.right,
          face.normal_magnetic_field, face.adiabatic_index, ray_speed);
      if (result.outcome == hllx::Outcome::Supersonic) {
        continue;
      }
      CHECK(result.outcome == hllx::Outcome::FieldAligned);
      ++branch;
      const srmhd::StateVector expected = hydro_hllc(
          face.left, face.right, face.normal_magnetic_field, ray_speed);
      srmhd::StateVector left_state{};
      srmhd::StateVector left_flux{};
      srmhd::state_and_flux(make_not_null(&left_state),
                            make_not_null(&left_flux), face.left,
                            face.normal_magnetic_field);
      // The contact speed is the root of a quadratic, computed here and in
      // the kernel in different translation units, whose rounding (FMA
      // contraction) differs: 3e-11 of the scale was seen, near a double root.
      const Approx local_approx = Approx::custom().epsilon(1.0e-10).scale(
          largest_magnitude(left_state, left_flux));
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        CAPTURE(i);
        CHECK(gsl::at(flux, i) == local_approx(gsl::at(expected, i)));
      }
    }
  }
  CHECK(branch > 300);
}

// With B^t = 0 and B_n^2 v_t^2 / 2 above the tolerance the branch is not
// taken, and identical states give the flux of that state. The test of
// v^t is needed: the closed form misses the mass flux of such a state.
void test_transverse_velocity_condition(
    const gsl::not_null<std::mt19937*> generator) {
  const ScopedFpeState disable_fpes(false);
  {
    INFO("the ambient gas of the sigma = 10 rotor, moving across the field");
    const double bn = 3.16;
    const auto state =
        ideal_gas_state(1.0, 0.1, {{0.1, 0.1, 0.0}}, {{0.0, 0.0}}, 5.0 / 3.0);
    CHECK_FALSE(hllx::takes_field_aligned_branch(
        state, state, bn, hllx::field_aligned_tolerance,
        hllx::field_aligned_pressure_tolerance));
    srmhd::StateVector u{};
    srmhd::StateVector f{};
    srmhd::state_and_flux(make_not_null(&u), make_not_null(&f), state, bn);
    for (const double ray_speed : {-0.3, 0.0, 0.2}) {
      CAPTURE(ray_speed);
      srmhd::StateVector flux{};
      const auto result = hllx::hllx_flux(make_not_null(&flux), state, state,
                                          bn, 5.0 / 3.0, ray_speed);
      CHECK(result.outcome != hllx::Outcome::FieldAligned);
      CHECK(result.outcome != hllx::Outcome::FieldAlignedFallback);
      const Approx local_approx =
          Approx::custom().epsilon(1.0e-6).scale(largest_magnitude(u, f));
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        CHECK(gsl::at(flux, i) ==
              local_approx(gsl::at(f, i) - ray_speed * gsl::at(u, i)));
      }
      // the closed form, had it been taken, misses the mass flux inside
      // its fan
      if (ray_speed != 0.0) {
        continue;
      }
      const auto speeds = srmhd::fast_speed_bounds(state, bn);
      REQUIRE(speeds.has_value());
      const srmhd::StateVector closed_form = hllx::field_aligned_flux(
          state, state, u, f, u, f, (*speeds)[0], (*speeds)[1], bn, ray_speed);
      const double expected_mass_flux = f[0] - ray_speed * u[0];
      CHECK(std::abs(closed_form[0] - expected_mass_flux) >
            1.0e-3 * u[0] * (0.1 + std::sqrt(state.sound_speed_squared)));
    }
  }
  // Random aligned faces: v^t below the tolerance takes the branch, above it
  // does not.
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  for (size_t sample = 0; sample < 100; ++sample) {
    CAPTURE(sample);
    Face face = aligned_face(generator);
    const double bn = face.normal_magnetic_field;
    const double limit =
        std::sqrt(2.0 * hllx::field_aligned_pressure_tolerance *
                  face.left.pressure) /
        std::abs(bn);
    const double factor = sample % 2 == 0 ? 0.5 : 2.0;
    const double vt = factor * limit;
    if (vt > 0.3) {
      continue;
    }
    face.right = face.left;
    face.left.velocity[1] =
        vt * (2.0 * unit(*generator) - 1.0 > 0.0 ? 1.0 : -1.0);
    face.right.velocity[1] = face.left.velocity[1];
    CHECK(hllx::takes_field_aligned_branch(
              face.left, face.right, bn, hllx::field_aligned_tolerance,
              hllx::field_aligned_pressure_tolerance) == (factor < 1.0));
    srmhd::StateVector u{};
    srmhd::StateVector f{};
    srmhd::state_and_flux(make_not_null(&u), make_not_null(&f), face.left, bn);
    srmhd::StateVector flux{};
    const auto result =
        hllx::hllx_flux(make_not_null(&flux), face.left, face.right, bn,
                        face.adiabatic_index, 0.0);
    CHECK((result.outcome == hllx::Outcome::FieldAligned) == (factor < 1.0));
    if (factor > 1.0) {
      const Approx local_approx =
          Approx::custom().epsilon(1.0e-6).scale(largest_magnitude(u, f));
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        CHECK(gsl::at(flux, i) == local_approx(gsl::at(f, i)));
      }
    }
  }
}

// Each condition of the gate on its own: the transverse field against the
// normal field and against the pressure, the transverse velocity, the Alfven
// speed against the sound speed, and a vanishing normal field.
void test_gate_conditions() {
  const double gamma = 5.0 / 3.0;
  const double pressure = 0.5;
  const auto state = [&gamma, &pressure](const double bt, const double vt) {
    return ideal_gas_state(1.0, pressure, {{0.2, vt, 0.0}}, {{bt, 0.0}}, gamma);
  };
  const auto aligned = state(0.0, 0.0);
  const auto passes = [&aligned](const srmhd::PrimitiveState& s,
                                 const double bn) {
    const bool left = hllx::takes_field_aligned_branch(
        s, aligned, bn, hllx::field_aligned_tolerance,
        hllx::field_aligned_pressure_tolerance);
    const bool right = hllx::takes_field_aligned_branch(
        aligned, s, bn, hllx::field_aligned_tolerance,
        hllx::field_aligned_pressure_tolerance);
    CHECK(left == right);
    return left;
  };
  CHECK(passes(aligned, 4.0));
  CHECK(passes(aligned, -4.0));
  // |B^t| <= 0.01 |B^n| = 0.04 binds before B_t^2 / 2 <= 0.01 p
  CHECK(passes(state(0.039, 0.0), 4.0));
  CHECK_FALSE(passes(state(0.041, 0.0), 4.0));
  // at B^n = 40 the pressure binds: |B^t| <= 0.1
  CHECK(passes(state(0.099, 0.0), 40.0));
  CHECK_FALSE(passes(state(0.101, 0.0), 40.0));
  // (B^n)^2 v_t^2 / 2 <= 0.01 p: |v^t| <= 0.025 at B^n = 4
  CHECK(passes(state(0.0, 0.024), 4.0));
  CHECK_FALSE(passes(state(0.0, 0.026), 4.0));
  CHECK_FALSE(passes(state(0.0, -0.026), 4.0));
  // The fallback's tolerances are wider in B^t and narrower in the pressures.
  // At p = 2 (v_A^2 = 0.73 > c_s^2 = 0.56) |B^t| = 0.05 passes the fallback
  // (|B^t| <= 0.2 and B_t^2 / 2 <= 0.002) but not the primary (|B^t| <= 0.04);
  // at p = 0.5 |v^t| = 0.01 passes the primary ((B^n)^2 v_t^2 / 2 = 8e-4 <=
  // 5e-3) but not the fallback (<= 5e-4).
  const auto warm = [&gamma](const double bt) {
    return ideal_gas_state(1.0, 2.0, {{0.2, 0.0, 0.0}}, {{bt, 0.0}}, gamma);
  };
  CHECK(hllx::takes_field_aligned_branch(
      warm(0.05), warm(0.0), 4.0, hllx::fallback_field_aligned_tolerance,
      hllx::fallback_field_aligned_pressure_tolerance));
  CHECK_FALSE(hllx::takes_field_aligned_branch(
      warm(0.05), warm(0.0), 4.0, hllx::field_aligned_tolerance,
      hllx::field_aligned_pressure_tolerance));
  CHECK(passes(state(0.0, 0.01), 4.0));
  CHECK_FALSE(hllx::takes_field_aligned_branch(
      state(0.0, 0.01), aligned, 4.0, hllx::fallback_field_aligned_tolerance,
      hllx::fallback_field_aligned_pressure_tolerance));
  // v_A < c_s, and no normal field
  CHECK_FALSE(passes(aligned, 0.5));
  CHECK_FALSE(passes(aligned, 0.0));
}

// A copy of `state` with every value times 1 + 4 eps u, u uniform in
// [-1, 1]: on a face where round-off decides the root, the copies take each.
srmhd::PrimitiveState nudged(const srmhd::PrimitiveState& state,
                             const gsl::not_null<std::mt19937*> generator) {
  std::uniform_real_distribution<double> symmetric(-1.0, 1.0);
  const auto nudge = [&generator, &symmetric](const double value) {
    return value * (1.0 + 4.0 * std::numeric_limits<double>::epsilon() *
                              symmetric(*generator));
  };
  srmhd::PrimitiveState result = state;
  result.rest_mass_density = nudge(state.rest_mass_density);
  result.specific_internal_energy = nudge(state.specific_internal_energy);
  result.pressure = nudge(state.pressure);
  result.sound_speed_squared = nudge(state.sound_speed_squared);
  for (double& component : result.velocity) {
    component = nudge(component);
  }
  for (double& component : result.transverse_magnetic_field) {
    component = nudge(component);
  }
  return result;
}

// The contact of a converged seven-wave fan is closed, so the fan
// averages to the state of the HLL fan between its fast speeds, to the
// tolerance of the iteration. The fluxes of the other regions follow from
// the jump conditions by construction. hllx_flux gives the flux of the same
// fan.
void test_integral_consistency(const gsl::not_null<std::mt19937*> generator) {
  const ScopedFpeState disable_fpes(false);
  size_t converged = 0;
  size_t other_roots = 0;
  double worst = 0.0;
  for (size_t sample = 0; sample < 500 and converged < 30; ++sample) {
    CAPTURE(sample);
    const Face face = random_face(generator, 0.3);
    const auto problem = seven_wave_problem(face, 0.0);
    if (not problem.has_value()) {
      continue;
    }
    const hllx::Context& c = problem->context;
    std::array<double, 7> row{};
    std::array<double, 7> column{};
    hllx::SevenWaveFan fan{};
    hllx::scales(make_not_null(&row), make_not_null(&column),
                 make_not_null(&fan), c, problem->seed);
    hllx::Unknowns z = problem->seed;
    size_t steps = 0;
    if (not hllx::newton(make_not_null(&z), make_not_null(&fan),
                         make_not_null(&steps), c, row, column)) {
      continue;
    }
    ++converged;
    double norm = 0.0;
    for (size_t i = 0; i < 7; ++i) {
      norm += square(gsl::at(fan.residual, i) / gsl::at(row, i));
    }
    CHECK(std::sqrt(norm) < hllx::newton_tolerance);
    CHECK(hllx::is_admissible(fan, c, z));

    const std::array<const hllx::AuxiliaryState*, 6> states{
        {&fan.left_fast, &fan.left_rotational, &fan.left_slow, &fan.right_slow,
         &fan.right_rotational, &fan.right_fast}};
    const std::array<double, 7> speeds{
        {c.left_fast_speed, fan.left_rotational_speed, c.left_slow_speed,
         fan.contact_speed, c.right_slow_speed, fan.right_rotational_speed,
         c.right_fast_speed}};
    srmhd::StateVector average{};
    for (size_t region = 0; region < 6; ++region) {
      const srmhd::StateVector u = hllx::auxiliary_state_vector(
          *gsl::at(states, region), c.normal_magnetic_field);
      const double width =
          gsl::at(speeds, region + 1) - gsl::at(speeds, region);
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        gsl::at(average, i) += width * gsl::at(u, i);
      }
    }
    const srmhd::StateVector hll =
        srmhd::hll_state(c.left_state, c.left_flux, c.right_state, c.right_flux,
                         c.left_fast_speed, c.right_fast_speed);
    const double scale =
        std::max(largest_magnitude(c.left_state, c.left_flux),
                 largest_magnitude(c.right_state, c.right_flux));
    for (size_t i = 0; i < srmhd::number_of_components; ++i) {
      CAPTURE(i);
      const double difference = std::abs(
          gsl::at(average, i) / (c.right_fast_speed - c.left_fast_speed) -
          gsl::at(hll, i));
      worst = std::max(worst, difference / scale);
      CHECK(difference <= 1.0e-8 * scale);
    }

    // hllx_flux solves the same problem; the context here is built in this
    // file, which may contract a product and a sum into one rounding where
    // the kernel does not, so the two agree to the iteration's tolerance.
    // Where that round-off decides the root (the kernel's first solve fails,
    // or ends on another root), a copy of the face with every value nudged
    // by 4 ulp takes this one.
    srmhd::StateVector expected = hllx::sample_fan(fan, c);
    expected[srmhd::energy_index] =
        expected[srmhd::energy_index] - expected[srmhd::density_index];
    const auto same_fan = [&expected, &scale](const hllx::Result& result,
                                              const srmhd::StateVector& flux) {
      if (result.outcome != hllx::Outcome::SevenWave) {
        return false;
      }
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        if (std::abs(gsl::at(flux, i) - gsl::at(expected, i)) >
            1.0e-8 * (scale + std::abs(gsl::at(expected, i)))) {
          return false;
        }
      }
      return true;
    };
    srmhd::StateVector flux{};
    const auto result =
        hllx::hllx_flux(make_not_null(&flux), face.left, face.right,
                        face.normal_magnetic_field, face.adiabatic_index, 0.0);
    if (not same_fan(result, flux)) {
      ++other_roots;
      bool found = false;
      for (size_t copy = 0; copy < 400 and not found; ++copy) {
        srmhd::StateVector copy_flux{};
        const auto copy_result = hllx::hllx_flux(
            make_not_null(&copy_flux), nudged(face.left, generator),
            nudged(face.right, generator), face.normal_magnetic_field,
            face.adiabatic_index, 0.0);
        found = same_fan(copy_result, copy_flux);
      }
      CAPTURE(result.outcome);
      CHECK(found);
    }
  }
  CAPTURE(worst);
  CAPTURE(other_roots);
  CHECK(converged == 30);
  CHECK(other_roots <= 3);
}

// An exact fan. The isolated contact wave and the isolated rotational
// wave of Table 1 of Mignone et al. (2009) are seven-wave fans with fronts of
// zero strength: on either side of the wave the flux is that of the input
// state there. The table gives the rotational wave to six digits.
void test_isolated_waves() {
  const ScopedFpeState disable_fpes(false);
  const double adiabatic_index = 5.0 / 3.0;
  const auto check = [&adiabatic_index](const Face& face,
                                        const double tolerance) {
    srmhd::StateVector left_state{};
    srmhd::StateVector left_flux{};
    srmhd::StateVector right_state{};
    srmhd::StateVector right_flux{};
    srmhd::state_and_flux(make_not_null(&left_state), make_not_null(&left_flux),
                          face.left, face.normal_magnetic_field);
    srmhd::state_and_flux(make_not_null(&right_state),
                          make_not_null(&right_flux), face.right,
                          face.normal_magnetic_field);
    const double wave_speed =
        (right_flux[srmhd::density_index] - left_flux[srmhd::density_index]) /
        (right_state[srmhd::density_index] - left_state[srmhd::density_index]);
    const Approx local_approx = Approx::custom().epsilon(tolerance).scale(
        std::max(largest_magnitude(left_state, left_flux),
                 largest_magnitude(right_state, right_flux)));
    for (const double offset : {-0.05, 0.05}) {
      const double ray_speed = wave_speed + offset;
      srmhd::StateVector flux{};
      const auto result = hllx::hllx_flux(
          make_not_null(&flux), face.left, face.right,
          face.normal_magnetic_field, adiabatic_index, ray_speed);
      CHECK(result.outcome == hllx::Outcome::SevenWave);
      const auto& state = offset < 0.0 ? left_state : right_state;
      const auto& input_flux = offset < 0.0 ? left_flux : right_flux;
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        CAPTURE(i);
        CHECK(gsl::at(flux, i) == local_approx(gsl::at(input_flux, i) -
                                               ray_speed * gsl::at(state, i)));
      }
    }
    return wave_speed;
  };
  {
    INFO("contact wave");
    const Face face{ideal_gas_state(10.0, 1.0, {{0.0, 0.7, 0.2}}, {{1.0, 0.5}},
                                    adiabatic_index),
                    ideal_gas_state(1.0, 1.0, {{0.0, 0.7, 0.2}}, {{1.0, 0.5}},
                                    adiabatic_index),
                    5.0, adiabatic_index};
    CHECK(check(face, 1.0e-9) == approx(0.0));
  }
  {
    INFO("rotational wave");
    const Face face{ideal_gas_state(1.0, 1.0, {{0.4, -0.3, 0.5}}, {{1.0, -1.6}},
                                    adiabatic_index),
                    ideal_gas_state(1.0, 1.0, {{0.377347, -0.482389, 0.424190}},
                                    {{-0.1, -2.178213}}, adiabatic_index),
                    2.4, adiabatic_index};
    const double wave_speed = check(face, 1.0e-5);
    const Approx table_digits = Approx::custom().epsilon(1.0e-4).scale(1.0);
    CHECK(wave_speed == table_digits(0.0));
  }
}

// Identical states give the flux of that state on every ray,
// to the tolerance of HLLD's iteration that the seven-wave fan starts from.
void test_uniform_state(const gsl::not_null<std::mt19937*> generator) {
  const ScopedFpeState disable_fpes(false);
  for (size_t sample = 0; sample < 100; ++sample) {
    CAPTURE(sample);
    Face face = random_face(generator, 0.0, sample % 2 == 0 ? 1.0 : 10.0);
    face.right = face.left;
    srmhd::StateVector state{};
    srmhd::StateVector flux{};
    srmhd::state_and_flux(make_not_null(&state), make_not_null(&flux),
                          face.left, face.normal_magnetic_field);
    const Approx local_approx =
        Approx::custom().epsilon(1.0e-5).scale(largest_magnitude(state, flux));
    for (const double ray_speed : {-0.999, -0.3, 0.0, 0.2, 0.999}) {
      CAPTURE(ray_speed);
      srmhd::StateVector result{};
      hllx::hllx_flux(make_not_null(&result), face.left, face.right,
                      face.normal_magnetic_field, face.adiabatic_index,
                      ray_speed);
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        CHECK(gsl::at(result, i) ==
              local_approx(gsl::at(flux, i) - ray_speed * gsl::at(state, i)));
      }
    }
  }
}

// The slow speeds are kept 0.05 of their intervals away from the ends.
void test_clamp() {
  const auto clamped = [](const double left, const double right) {
    double l = left;
    double r = right;
    hllx::clamp_slow_speeds(make_not_null(&l), make_not_null(&r), -0.5, 0.1,
                            0.6);
    return std::array<double, 2>{{l, r}};
  };
  CHECK(clamped(-0.2, 0.3) == std::array<double, 2>{{-0.2, 0.3}});
  CHECK(clamped(-0.49, 0.59)[0] == approx(-0.47));
  CHECK(clamped(-0.49, 0.59)[1] == approx(0.575));
  CHECK(clamped(0.09, 0.11)[0] == approx(0.07));
  CHECK(clamped(0.09, 0.11)[1] == approx(0.125));
}
}  // namespace

SPECTRE_TEST_CASE("Unit.GrMhd.ValenciaDivClean.BoundaryCorrections.HllxKernel",
                  "[Unit][GrMhd]") {
  MAKE_GENERATOR(gen);
  test_region_maps(make_not_null(&gen));
  test_residual_column(make_not_null(&gen));
  test_five_wave_part(make_not_null(&gen));
  test_field_aligned_branch(make_not_null(&gen));
  test_transverse_velocity_condition(make_not_null(&gen));
  test_gate_conditions();
  test_integral_consistency(make_not_null(&gen));
  test_isolated_waves();
  test_uniform_state(make_not_null(&gen));
  test_clamp();
}
