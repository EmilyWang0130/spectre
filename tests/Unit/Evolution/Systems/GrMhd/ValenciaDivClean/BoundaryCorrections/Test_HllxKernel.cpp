// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <optional>
#include <random>
#include <vector>

#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/HlldKernel.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/HllxKernel.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/SpecialRelativisticMhd.hpp"
#include "Framework/Pypp.hpp"
#include "Framework/SetupLocalPythonEnvironment.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/KernelTestHelpers.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/ErrorHandling/FloatingPointExceptions.hpp"
#include "Utilities/Gsl.hpp"

namespace {
namespace srmhd = grmhd::ValenciaDivClean::SpecialRelativisticMhd_detail;
namespace hlld =
    grmhd::ValenciaDivClean::BoundaryCorrections::HlldKernel_detail;
namespace hllx =
    grmhd::ValenciaDivClean::BoundaryCorrections::HllxKernel_detail;

namespace helpers = TestHelpers::grmhd::ValenciaDivClean::BoundaryCorrections;
using helpers::describe;
using helpers::Face;
using helpers::ideal_gas_state;
using helpers::is_genuine_root;
using helpers::midpoint_rays;
using helpers::random_face;
using helpers::reference_state;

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
// the speeds of the HLLD fan's rotational waves and contact; and the slow
// speeds before the clamp. Empty where the face does not reach the seven-wave
// stage.
struct SevenWaveProblem {
  hllx::Context context;
  hllx::Unknowns seed;
  double left_rotational_speed;
  double contact_speed;
  double right_rotational_speed;
  std::array<double, 2> unclamped_slow_speeds;
};

std::optional<SevenWaveProblem> seven_wave_problem(const Face& face,
                                                   const double ray_speed) {
  const double bn = face.normal_magnetic_field;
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
  // a face inside the gates whose contact speed passes the branch's check
  if (hllx::takes_field_aligned_branch(
          face.left, face.right, bn, hllx::field_aligned_tolerance,
          hllx::field_aligned_pressure_tolerance) and
      hllx::field_aligned_flux(face.left, face.right, left_state, left_flux,
                               right_state, right_flux, left_speed, right_speed,
                               bn, ray_speed)
          .has_value()) {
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
  problem.unclamped_slow_speeds = {{c.left_slow_speed, c.right_slow_speed}};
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
    // A front at the contact speed leaves the density free at a given total
    // pressure, and a front at an Alfven speed of the state the transverse
    // field, so the jump map is singular at these speeds. Near an Alfven speed
    // its round-off error is up to 2e-16 divided by the distance of the speed
    // from it (the random faces of 3560 seeds, in five builds). The speeds are
    // kept 0.1 away from the contact speed and 1e-3 from the Alfven speeds, the
    // normal components of the k vectors at eta = -sqrt(w) and sqrt(w), where
    // the round trip holds to 2e-13; the tolerance is a hundred times that.
    const std::array<double, 2> alfven_speeds{
        {hllx::k_vector(x, bn, -std::sqrt(x[6]))[0],
         hllx::k_vector(x, bn, std::sqrt(x[6]))[0]}};
    for (const double speed : {-0.95, -0.4, 0.3, 0.97}) {
      if (std::abs(speed - x[1]) < 0.1 or
          std::abs(speed - alfven_speeds[0]) < 1.0e-3 or
          std::abs(speed - alfven_speeds[1]) < 1.0e-3) {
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
              Approx::custom().epsilon(2.0e-11).scale(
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

// Without any field, on faces with jumps of 0.1 (those of the HLLD kernel's
// test of the vanishing field), HLLx keeps the HLLD fan, whose seed comes
// from the quadratic: on rays across the fan its flux is hlld::hlld_flux's
// bit for bit.
void test_vanishing_field(const gsl::not_null<std::mt19937*> generator) {
  const ScopedFpeState disable_fpes(false);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  for (size_t sample = 0; sample < 200; ++sample) {
    CAPTURE(sample);
    Face face = random_face(generator, 0.1);
    face.normal_magnetic_field = 0.0;
    face.left.transverse_magnetic_field = {{0.0, 0.0}};
    face.right.transverse_magnetic_field = {{0.0, 0.0}};
    const auto left_bounds = srmhd::fast_speed_bounds(face.left, 0.0);
    const auto right_bounds = srmhd::fast_speed_bounds(face.right, 0.0);
    REQUIRE(left_bounds.has_value());
    REQUIRE(right_bounds.has_value());
    const double left_speed = std::min((*left_bounds)[0], (*right_bounds)[0]);
    const double right_speed = std::max((*left_bounds)[1], (*right_bounds)[1]);
    for (size_t ray = 0; ray < 2; ++ray) {
      // a ray inside the fan, away from its edges
      const double ray_speed = left_speed + (right_speed - left_speed) *
                                                (0.05 + 0.9 * unit(*generator));
      CAPTURE(ray_speed);
      srmhd::StateVector flux{};
      const auto result =
          hllx::hllx_flux(make_not_null(&flux), face.left, face.right, 0.0,
                          face.adiabatic_index, ray_speed);
      srmhd::StateVector hlld_flux{};
      hlld::hlld_flux(make_not_null(&hlld_flux), face.left, face.right, 0.0,
                      face.adiabatic_index, ray_speed);
      CHECK(result.outcome == hllx::Outcome::FanFromQuadraticSeed);
      CHECK(flux == hlld_flux);
    }
  }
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
      // The kernel writes the star states differently: about a hundred times
      // the largest difference found on random faces.
      const Approx local_approx = Approx::custom().epsilon(5.2e-11).scale(
          largest_magnitude(left_state, left_flux));
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        CAPTURE(i);
        CHECK(gsl::at(flux, i) == local_approx(gsl::at(expected, i)));
      }
    }
  }
  CHECK(branch > 300);
}

// Identical states give the flux of that state on every ray to round-off,
// in the field-aligned branch as outside it: the largest difference on seeds
// 1-10 000 was 5.5e-13 of the scale, in five builds, outside the branch, and
// in it 6.7e-16 on 1.2e7 states drawn inside its gates; the tolerance is a
// hundred times the larger.
constexpr double uniform_state_tolerance = 5.5e-11;

// With B^t = 0 and B_n^2 v_t^2 / 2 above the tolerance the branch is not
// taken, below it it is, and identical states give the flux of that state
// either way. The closed form gives it too, far outside the gates: what the
// test of v^t bounds is the rotational waves that a jump of v^t drives,
// which the branch does not resolve.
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
      // the closed form, had it been taken, gives the state's own flux
      const auto speeds = srmhd::fast_speed_bounds(state, bn);
      REQUIRE(speeds.has_value());
      const auto closed_form = hllx::field_aligned_flux(
          state, state, u, f, u, f, (*speeds)[0], (*speeds)[1], bn, ray_speed);
      REQUIRE(closed_form.has_value());
      const Approx uniform_approx = Approx::custom()
                                        .epsilon(uniform_state_tolerance)
                                        .scale(largest_magnitude(u, f));
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        CHECK(gsl::at(*closed_form, i) ==
              uniform_approx(gsl::at(f, i) - ray_speed * gsl::at(u, i)));
      }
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
    const Approx local_approx =
        Approx::custom()
            .epsilon(factor < 1.0 ? uniform_state_tolerance : 1.0e-6)
            .scale(largest_magnitude(u, f));
    for (size_t i = 0; i < srmhd::number_of_components; ++i) {
      CHECK(gsl::at(flux, i) == local_approx(gsl::at(f, i)));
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
// fan where its states are physical, and not that fan elsewhere.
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
    if (not hllx::states_are_physical(fan, c.normal_magnetic_field)) {
      CHECK_FALSE(same_fan(result, flux));
      continue;
    }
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

// The flux of identical states on a ray against the state's own, every
// component within uniform_state_tolerance of the scale.
//
// In the field-aligned branch the hydrodynamic variables (D, S_n,
// E' = E - (B^n)^2 / 2) of a state obey S_n = (E' + p') v^n - Delta, with
// p' = F(S_n) + (B^n)^2 / 2 - S_n v^n and
//   Delta = (B^n)^2 v^n |v^t|^2 + B^n (1 - (v^n)^2) v^t . B^t,
// and the star regions of `field_aligned_flux` the same relation with
// Delta*, taken from the HLL state and flux of B^t. For identical states
// those are the state's B^t and F(B^t), so Delta* is the state's Delta at
// v^n, the contact speed is v^n and the star states are the state: the flux
// is the state's own on every ray, as outside the branch.
void check_uniform_flux(const srmhd::PrimitiveState& state,
                        const double normal_magnetic_field,
                        const double adiabatic_index, const double ray_speed) {
  srmhd::StateVector u{};
  srmhd::StateVector f{};
  srmhd::state_and_flux(make_not_null(&u), make_not_null(&f), state,
                        normal_magnetic_field);
  srmhd::StateVector expected{};
  for (size_t i = 0; i < srmhd::number_of_components; ++i) {
    gsl::at(expected, i) = gsl::at(f, i) - ray_speed * gsl::at(u, i);
  }
  srmhd::StateVector result{};
  const hllx::Outcome outcome =
      hllx::hllx_flux(make_not_null(&result), state, state,
                      normal_magnetic_field, adiabatic_index, ray_speed)
          .outcome;
  const Approx local_approx = Approx::custom()
                                  .epsilon(uniform_state_tolerance)
                                  .scale(largest_magnitude(u, f));
  if (hllx::takes_field_aligned_branch(
          state, state, normal_magnetic_field, hllx::field_aligned_tolerance,
          hllx::field_aligned_pressure_tolerance)) {
    CHECK((outcome == hllx::Outcome::FieldAligned or
           outcome == hllx::Outcome::Supersonic));
  }
  for (size_t i = 0; i < srmhd::number_of_components; ++i) {
    CAPTURE(i);
    CHECK(gsl::at(result, i) == local_approx(gsl::at(expected, i)));
  }
}

// Identical states on every ray (check_uniform_flux): those of random faces,
// and states drawn inside the gates of the field-aligned branch with a
// transverse field and velocity of random directions and sizes up to 0.99 of
// the gates' limits, the first with v^n = 0 and the two parallel, whose mass
// flux on the ray 0 vanishes.
void test_uniform_state(const gsl::not_null<std::mt19937*> generator) {
  const ScopedFpeState disable_fpes(false);
  const std::array<double, 5> rays{{-0.999, -0.3, 0.0, 0.2, 0.999}};
  for (size_t sample = 0; sample < 100; ++sample) {
    CAPTURE(sample);
    const Face face = random_face(generator, 0.0, sample % 2 == 0 ? 1.0 : 10.0);
    for (const double ray_speed : rays) {
      CAPTURE(ray_speed);
      check_uniform_flux(face.left, face.normal_magnetic_field,
                         face.adiabatic_index, ray_speed);
    }
  }
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  const double adiabatic_index = 5.0 / 3.0;
  for (size_t sample = 0; sample < 100; ++sample) {
    CAPTURE(sample);
    const double rho = 0.5 + unit(*generator);
    const double pressure = rho * (0.1 + 0.4 * unit(*generator));
    const double v_n = sample == 0 ? 0.0 : 0.3 * (2.0 * unit(*generator) - 1.0);
    // v_A^2 = (B^n)^2 / (rho h + (B^n)^2) between c_s^2 and 0.95
    const double rho_h =
        rho + pressure * adiabatic_index / (adiabatic_index - 1.0);
    const double sound_speed_squared = adiabatic_index * pressure / rho_h;
    const double alfven_speed_squared =
        sound_speed_squared +
        (0.95 - sound_speed_squared) * (0.05 + 0.95 * unit(*generator));
    const double b_n =
        (unit(*generator) < 0.5 ? -1.0 : 1.0) *
        std::sqrt(rho_h * alfven_speed_squared / (1.0 - alfven_speed_squared));
    // The gates: |B^t| <= eps |B^n|, |B^t|^2 / 2 <= eps_p p and
    // (B^n)^2 |v^t|^2 / 2 <= eps_p p.
    const double pressure_limit =
        std::sqrt(2.0 * hllx::field_aligned_pressure_tolerance * pressure);
    const double b_t = 0.99 *
                       std::min(hllx::field_aligned_tolerance * std::abs(b_n),
                                pressure_limit) *
                       (sample == 0 ? 1.0 : unit(*generator));
    const double v_t = 0.99 * pressure_limit / std::abs(b_n) *
                       (sample == 0 ? 1.0 : unit(*generator));
    const double b_angle = 2.0 * std::numbers::pi * unit(*generator);
    const double v_angle =
        sample == 0 ? b_angle : 2.0 * std::numbers::pi * unit(*generator);
    CAPTURE(rho);
    CAPTURE(pressure);
    CAPTURE(v_n);
    CAPTURE(b_n);
    CAPTURE(b_t);
    CAPTURE(v_t);
    const srmhd::PrimitiveState state = ideal_gas_state(
        rho, pressure,
        {{v_n, v_t * std::cos(v_angle), v_t * std::sin(v_angle)}},
        {{b_t * std::cos(b_angle), b_t * std::sin(b_angle)}}, adiabatic_index);
    REQUIRE(hllx::takes_field_aligned_branch(
        state, state, b_n, hllx::field_aligned_tolerance,
        hllx::field_aligned_pressure_tolerance));
    for (const double ray_speed : rays) {
      CAPTURE(ray_speed);
      check_uniform_flux(state, b_n, adiabatic_index, ray_speed);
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

// The tests against an independent reference,
// SpecialRelativisticMhdReference.py, called through KernelReference.py: the
// seven-wave fan derived from the jump conditions without any solver's code.
// The reference finds no root and takes the four speeds as given. It is
// evaluated at the unknowns of the test's own solve with the kernel's speeds,
// so that round-off is the only difference between the two, but for the flux
// of `hllx_flux`, which solves the face again (see solver_flux_tolerance).

// The tolerances, about a hundred times the largest differences found on
// 1.4e5 random faces of each family: of the six states and the rotational and
// contact speeds; of the residuals; of the flux on a ray; of the field-aligned
// flux; of the seed; of the slow speeds before the clamp.
constexpr double seven_wave_state_tolerance = 2.1e-9;
constexpr double seven_wave_residual_tolerance = 3.0e-9;
constexpr double seven_wave_flux_tolerance = 1.0e-11;
constexpr double field_aligned_flux_tolerance = 8.7e-12;
// Of the field-aligned flux with a transverse field and velocity, of its jump
// conditions, and of the field-aligned flux on five faces evaluated at 30
// digits: a hundred times the largest differences found on seeds 1-3560, in
// five builds.
constexpr double field_aligned_transverse_tolerance = 8.4e-14;
constexpr double field_aligned_jump_tolerance = 1.3e-14;
constexpr double field_aligned_exact_tolerance = 3.0e-14;
constexpr double seed_tolerance = 1.4e-13;
constexpr double slow_speed_tolerance = 2.6e-12;
// `hllx_flux` builds the seven-wave problem itself. Where that rounds
// otherwise than `seven_wave_problem` (as when the kernel and the test are
// compiled with different floating-point contraction), the two solves can stop
// on either side of newton_tolerance, a step apart. Their fluxes on a ray then
// differ by the norm of the scaled residuals at the earlier stop, below
// newton_tolerance, times the flux's sensitivity to it, which was at most 3.4
// on the 1.3e6 rays of 3560 seeds: by up to 3.4e-10 of the scale. The
// tolerance leaves a factor of about thirty.
constexpr double solver_flux_tolerance = 100.0 * hllx::newton_tolerance;

// The families of random faces, `random_face` at the jumps 0.05 and 0.3.
struct Family {
  const char* name;
  double jump;
};
constexpr size_t faces_per_family = 40;
constexpr std::array<Family, 2> families{
    {{"jump 0.05", 0.05}, {"jump 0.3", 0.3}}};

// A moved seed is the seed with each unknown moved by up to this fraction.
constexpr double seed_move = 0.03;

// A moved seed is compared only where each inner front of the reference's fan
// is at least this fraction of the fan's width away from the normal velocity
// of the gas on both of its sides. Where a front moves almost with the gas,
// the jump conditions across it are nearly singular, and round-off in either
// code is amplified.
constexpr double front_gap_fraction = 1.0e-3;

// The flux of a converged fan on a ray is compared with `sample_fan` only
// where each inner front of the reference's fan is at least this fraction of
// the fan's width away from the normal velocity of the gas on both of its
// sides, and each slow front at least this fraction away from the rotational
// front on its side. A slow front next to the rotational one moves near an
// Alfven speed of the state it starts from, where the jump map is singular
// (test_region_maps). Next to either set the largest difference on seeds
// 1-10 000 was 0.19 of seven_wave_flux_tolerance (in five builds); on the
// fans compared, about 93 % of them, it was 1.2e-2.
constexpr double converged_front_gap_fraction = 5.0e-3;

// The largest magnitude of the state vectors (with tau) and fluxes of a face.
double face_scale(const Face& face) {
  srmhd::StateVector left_state{};
  srmhd::StateVector left_flux{};
  srmhd::StateVector right_state{};
  srmhd::StateVector right_flux{};
  srmhd::state_and_flux(make_not_null(&left_state), make_not_null(&left_flux),
                        face.left, face.normal_magnetic_field);
  srmhd::state_and_flux(make_not_null(&right_state), make_not_null(&right_flux),
                        face.right, face.normal_magnetic_field);
  return std::max(largest_magnitude(left_state, left_flux),
                  largest_magnitude(right_state, right_flux));
}

// The reference's seven-wave fan at some unknowns, the first numbers that
// KernelReference.hllx_fan returns; the fluxes on the rays follow them.
constexpr size_t reference_fan_size = 92;

struct ReferenceSevenWaveFan {
  bool failed;
  bool admissible;
  std::array<double, 32> admissibility;
  // behind the left fast, rotational and slow fronts, then the right slow,
  // rotational and fast ones
  std::array<hllx::AuxiliaryState, 6> states;
  double left_rotational_speed;
  double right_rotational_speed;
  double contact_speed;
  std::array<double, 7> residual;
};

// The reference's seven-wave fan at the unknowns `z`, with the speeds of the
// context, and its flux on each of `rays`.
std::vector<double> call_reference(const Face& face,
                                   const hllx::Context& context,
                                   const hllx::Unknowns& z,
                                   const std::vector<double>& rays) {
  auto values = pypp::call<std::vector<double>>(
      "KernelReference", "hllx_fan", reference_state(face.left),
      reference_state(face.right), context.normal_magnetic_field,
      context.left_fast_speed, context.right_fast_speed,
      context.left_slow_speed, context.right_slow_speed,
      context.adiabatic_index, z, rays);
  REQUIRE(values.size() ==
          reference_fan_size + srmhd::number_of_components * rays.size());
  return values;
}

ReferenceSevenWaveFan reference_seven_wave_fan(
    const std::vector<double>& values) {
  ReferenceSevenWaveFan result{};
  result.failed = values[0] != 0.0;
  if (result.failed) {
    return result;
  }
  result.admissible = values[1] != 0.0;
  size_t next = 2;
  const auto take = [&values, &next](auto& destination) {
    for (auto& component : destination) {
      component = values[next];
      ++next;
    }
  };
  take(result.admissibility);
  for (auto& state : result.states) {
    take(state);
  }
  result.left_rotational_speed = values[next];
  result.right_rotational_speed = values[next + 1];
  result.contact_speed = values[next + 2];
  next += 3;
  take(result.residual);
  return result;
}

// The smaller of the two distances between a slow front and the rotational
// front on its side, in the reference's fan.
double smallest_slow_rotational_gap(const ReferenceSevenWaveFan& fan,
                                    const hllx::Context& context) {
  return std::min(
      std::abs(context.left_slow_speed - fan.left_rotational_speed),
      std::abs(context.right_slow_speed - fan.right_rotational_speed));
}

// The smallest of the eight distances between an inner front of the
// reference's fan (the two rotational and the two slow fronts) and the normal
// velocity of the gas on either side of it.
double smallest_front_gap(const ReferenceSevenWaveFan& fan,
                          const hllx::Context& context) {
  const std::array<double, 4> front_speeds{
      {fan.left_rotational_speed, context.left_slow_speed,
       context.right_slow_speed, fan.right_rotational_speed}};
  // the states on the two sides of each front: behind the left fast,
  // rotational and slow fronts are states 0, 1 and 2, then 3, 4 and 5
  const std::array<std::array<size_t, 2>, 4> sides{
      {{{0, 1}}, {{1, 2}}, {{3, 4}}, {{4, 5}}}};
  double gap = std::numeric_limits<double>::infinity();
  for (size_t front = 0; front < 4; ++front) {
    for (const size_t side : gsl::at(sides, front)) {
      gap = std::min(gap, std::abs(gsl::at(front_speeds, front) -
                                   gsl::at(fan.states, side)[1]));
    }
  }
  return gap;
}

// The kernel's seven-wave fan against the reference's, quantity by quantity:
// in each of the six states the density, the total enthalpy density and the
// total pressure relative to the face's scale, the velocity absolutely and the
// transverse field relative to the square root of the scale; the speeds
// absolutely; the residuals of the velocity absolutely, of the field relative
// to the square root of the scale and of the closure relative to the scale.
void check_seven_wave_fan(const hllx::SevenWaveFan& fan,
                          const ReferenceSevenWaveFan& expected,
                          const double scale) {
  // absolutely, relative to the square root of the scale, relative to it
  const auto approxes = [&scale](const double tolerance) {
    return std::array<Approx, 3>{
        {Approx::custom().epsilon(tolerance).scale(1.0),
         Approx::custom().epsilon(tolerance).scale(std::sqrt(scale)),
         Approx::custom().epsilon(tolerance).scale(scale)}};
  };
  const auto state_approx = approxes(seven_wave_state_tolerance);
  const auto residual_approx = approxes(seven_wave_residual_tolerance);
  // the kind of each component of a state: density, velocity (3), field (2),
  // total enthalpy density, total pressure; and of each residual: velocity
  // (3), field (2), closure (2)
  const std::array<size_t, 8> state_kinds{{2, 0, 0, 0, 1, 1, 2, 2}};
  const std::array<size_t, 7> residual_kinds{{0, 0, 0, 1, 1, 2, 2}};
  const std::array<const hllx::AuxiliaryState*, 6> states{
      {&fan.left_fast, &fan.left_rotational, &fan.left_slow, &fan.right_slow,
       &fan.right_rotational, &fan.right_fast}};
  for (size_t region = 0; region < 6; ++region) {
    CAPTURE(region);
    const hllx::AuxiliaryState& state = *gsl::at(states, region);
    const hllx::AuxiliaryState& reference = gsl::at(expected.states, region);
    for (size_t i = 0; i < 8; ++i) {
      CAPTURE(i);
      CHECK(gsl::at(state, i) == gsl::at(state_approx, gsl::at(state_kinds, i))(
                                     gsl::at(reference, i)));
    }
  }
  CHECK(fan.left_rotational_speed ==
        state_approx[0](expected.left_rotational_speed));
  CHECK(fan.right_rotational_speed ==
        state_approx[0](expected.right_rotational_speed));
  CHECK(fan.contact_speed == state_approx[0](expected.contact_speed));
  for (size_t i = 0; i < 7; ++i) {
    CAPTURE(i);
    CHECK(gsl::at(fan.residual, i) ==
          gsl::at(residual_approx,
                  gsl::at(residual_kinds, i))(gsl::at(expected.residual, i)));
  }
}

// What the assertions on a family count.
struct SevenWaveCounts {
  // the faces that reach the seven-wave stage
  size_t problems = 0;
  // the moved seeds compared, and the iterations from the seed that converge
  size_t moved = 0;
  size_t converged = 0;
  // the rays compared
  size_t rays = 0;
  // the converged fans whose flux on the rays `sample_fan` gives is compared
  size_t sampled_fans = 0;
  // the fans at the seed and at the converged unknowns on which the reference
  // fails
  size_t seeds_failed = 0;
  size_t converged_failed = 0;
  // the converged fans that hllx_flux returns (their states physical) and
  // the reference does not accept
  size_t not_admissible = 0;
};

// The seed (p, p, p, B_c, B_c) from the HLLD fan at its root against the
// reference's.
void check_seed(const Face& face, const SevenWaveProblem& problem,
                const double scale) {
  const hllx::Context& c = problem.context;
  const auto expected_seed = pypp::call<std::vector<double>>(
      "KernelReference", "hllx_seed", reference_state(face.left),
      reference_state(face.right), face.normal_magnetic_field,
      c.left_fast_speed, c.right_fast_speed, problem.seed[0]);
  REQUIRE(expected_seed.size() == 7);
  for (size_t i = 0; i < 7; ++i) {
    CAPTURE(i);
    CHECK(gsl::at(problem.seed, i) ==
          Approx::custom()
              .epsilon(seed_tolerance)
              .scale(i < 3 ? 0.0 : std::sqrt(scale))(expected_seed[i]));
  }
}

// The slow speeds of the seven-wave stage before the clamp, the means of the
// two sides' slow magnetosonic speeds, against the reference's.
void check_slow_speeds(const Face& face, const SevenWaveProblem& problem) {
  const auto speeds = pypp::call<std::vector<double>>(
      "KernelReference", "magnetosonic_speeds", reference_state(face.left),
      reference_state(face.right), face.normal_magnetic_field);
  REQUIRE(speeds.size() == 8);
  const Approx speed_approx =
      Approx::custom().epsilon(slow_speed_tolerance).scale(1.0);
  CHECK(problem.unclamped_slow_speeds[0] ==
        speed_approx(0.5 * (speeds[1] + speeds[5])));
  CHECK(problem.unclamped_slow_speeds[1] ==
        speed_approx(0.5 * (speeds[2] + speeds[6])));
}

// The seven-wave fan at the seed, and at the seed with each unknown moved by
// `moves`, against the reference's. A moved seed is compared only where the
// reference accepts the fan and no inner front moves almost with the gas:
// elsewhere a state can lie next to a singular point of the jump conditions,
// where round-off is unbounded.
void check_fans_near_seed(const gsl::not_null<SevenWaveCounts*> counts,
                          const Face& face, const hllx::Context& c,
                          const hllx::Unknowns& seed,
                          const std::array<double, 7>& moves,
                          const double scale) {
  {
    INFO("at the seed");
    const auto expected =
        reference_seven_wave_fan(call_reference(face, c, seed, {}));
    if (expected.failed) {
      ++counts->seeds_failed;
    } else {
      check_seven_wave_fan(hllx::evaluate_fan(seed, c), expected, scale);
    }
  }
  INFO("at the moved seed");
  hllx::Unknowns z = seed;
  for (size_t k = 0; k < 7; ++k) {
    gsl::at(z, k) *= 1.0 + gsl::at(moves, k);
  }
  CAPTURE(z);
  const auto expected =
      reference_seven_wave_fan(call_reference(face, c, z, {}));
  if (expected.failed or not expected.admissible or
      smallest_front_gap(expected, c) <
          front_gap_fraction * (c.right_fast_speed - c.left_fast_speed)) {
    return;
  }
  ++counts->moved;
  check_seven_wave_fan(hllx::evaluate_fan(z, c), expected, scale);
}

// The flux of the converged fan on each ray, from `sample_fan` where
// `compare_sample_fan` and, where it takes the seven-wave fan, from
// `hllx_flux`, against the reference's, which follows the reference's fan in
// `values`. `hllx_flux` solves the face again, so its flux is compared to the
// tolerance of the iteration's stopping rule.
void check_seven_wave_ray_fluxes(const gsl::not_null<SevenWaveCounts*> counts,
                                 const Face& face, const hllx::Context& c,
                                 const hllx::SevenWaveFan& fan,
                                 const std::vector<double>& rays,
                                 const std::vector<double>& values,
                                 const double scale,
                                 const bool compare_sample_fan) {
  const Approx flux_approx =
      Approx::custom().epsilon(seven_wave_flux_tolerance).scale(scale);
  const Approx solver_flux_approx =
      Approx::custom().epsilon(solver_flux_tolerance).scale(scale);
  for (size_t ray = 0; ray < rays.size(); ++ray) {
    const double ray_speed = rays[ray];
    CAPTURE(ray_speed);
    hllx::Context at_ray = c;
    at_ray.ray_speed = ray_speed;
    srmhd::StateVector flux = hllx::sample_fan(fan, at_ray);
    flux[srmhd::energy_index] -= flux[srmhd::density_index];
    ++counts->rays;
    const size_t offset =
        reference_fan_size + srmhd::number_of_components * ray;
    if (compare_sample_fan) {
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        CAPTURE(i);
        CHECK(gsl::at(flux, i) == flux_approx(values[offset + i]));
      }
    }
    srmhd::StateVector solver_flux{};
    const auto result = hllx::hllx_flux(make_not_null(&solver_flux), face.left,
                                        face.right, face.normal_magnetic_field,
                                        face.adiabatic_index, ray_speed);
    if (result.outcome == hllx::Outcome::SevenWave) {
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        CAPTURE(i);
        CHECK(gsl::at(solver_flux, i) ==
              solver_flux_approx(values[offset + i]));
      }
    }
  }
}

// Where `newton` converges from the seed: the fan there against the
// reference's; the kernel's root as a root of the reference's equations, to
// the tolerance of the iteration (the norm of the reference's residuals scaled
// as the iteration scales its own); and the flux on a ray in each of the six
// inner regions.
void check_converged_fan(const gsl::not_null<SevenWaveCounts*> counts,
                         const Face& face, const hllx::Context& c,
                         const hllx::Unknowns& seed, const double scale) {
  std::array<double, 7> row{};
  std::array<double, 7> column{};
  hllx::SevenWaveFan fan{};
  hllx::scales(make_not_null(&row), make_not_null(&column), make_not_null(&fan),
               c, seed);
  hllx::Unknowns z = seed;
  size_t steps = 0;
  if (not hllx::newton(make_not_null(&z), make_not_null(&fan),
                       make_not_null(&steps), c, row, column)) {
    return;
  }
  ++counts->converged;
  INFO("at the converged unknowns");
  const std::vector<double> rays = midpoint_rays(std::array<double, 7>{
      {c.left_fast_speed, fan.left_rotational_speed, c.left_slow_speed,
       fan.contact_speed, c.right_slow_speed, fan.right_rotational_speed,
       c.right_fast_speed}});
  const auto values = call_reference(face, c, z, rays);
  const auto expected = reference_seven_wave_fan(values);
  if (expected.failed) {
    ++counts->converged_failed;
    return;
  }
  check_seven_wave_fan(fan, expected, scale);
  if (hllx::states_are_physical(fan, c.normal_magnetic_field) and
      not expected.admissible) {
    ++counts->not_admissible;
  }
  double norm = 0.0;
  for (size_t i = 0; i < 7; ++i) {
    norm += square(gsl::at(expected.residual, i) / gsl::at(row, i));
  }
  CHECK(std::sqrt(norm) <= 2.0 * hllx::newton_tolerance);
  const bool compare_sample_fan =
      std::min(smallest_front_gap(expected, c),
               smallest_slow_rotational_gap(expected, c)) >=
      converged_front_gap_fraction * (c.right_fast_speed - c.left_fast_speed);
  if (compare_sample_fan) {
    ++counts->sampled_fans;
  }
  check_seven_wave_ray_fluxes(counts, face, c, fan, rays, values, scale,
                              compare_sample_fan);
}

// On the faces of a family that reach the seven-wave stage: the seed, the
// fans at the seed, at a moved seed and where the iteration converges, and
// the flux there. A face whose HLLD root is spurious is not compared.
void test_reference_seven_wave_family(
    const gsl::not_null<std::mt19937*> generator, const Family& family) {
  INFO("family " << family.name);
  std::uniform_real_distribution<double> symmetric(-1.0, 1.0);
  SevenWaveCounts counts{};
  for (size_t sample = 0; sample < faces_per_family; ++sample) {
    const Face face = random_face(generator, family.jump);
    // the draw of the moved seed, made on every face
    std::array<double, 7> moves{};
    for (double& move : moves) {
      move = seed_move * symmetric(*generator);
    }
    const auto problem = seven_wave_problem(face, 0.0);
    if (not problem.has_value()) {
      continue;
    }
    ++counts.problems;
    if (not is_genuine_root(
            problem->right_rotational_speed - problem->left_rotational_speed,
            face.normal_magnetic_field)) {
      continue;
    }
    const double scale = face_scale(face);
    INFO("face " << describe(face));
    check_slow_speeds(face, *problem);
    check_seed(face, *problem, scale);
    check_fans_near_seed(make_not_null(&counts), face, problem->context,
                         problem->seed, moves, scale);
    check_converged_fan(make_not_null(&counts), face, problem->context,
                        problem->seed, scale);
  }
  CHECK(counts.problems >= 15);
  CHECK(counts.converged >= 12);
  CHECK(counts.moved >= 10);
  CHECK(counts.rays >= 5 * counts.converged);
  CHECK(counts.sampled_fans >= counts.converged / 2);
  // The reference has a fan wherever the kernel has one, and accepts every fan
  // the kernel returns.
  CHECK(counts.seeds_failed == 0);
  CHECK(counts.converged_failed == 0);
  CHECK(counts.not_admissible == 0);
}

// An isolated slow shock, the exact case that the seven-wave fan reproduces
// and the HLLD fan cannot: two states joined by a left-going slow shock of
// speed s, built from the jump conditions with
// SpecialRelativisticMhdReference.py in double precision. With its left slow
// front at s, the right one at the right state's own slow speed and the exact
// unknowns, the fan is admissible, its residuals vanish, and its flux on each
// of four rays is that of the state upwind of the shock.
void test_slow_shock() {
  const double adiabatic_index = 5.0 / 3.0;
  const double b_n = 2.0;
  const double shock_speed = -0.6524728917559833;
  const Face face{
      ideal_gas_state(1.0, 1.0, {{0.1, 0.2, 0.0}}, {{0.5, 0.0}},
                      adiabatic_index),
      ideal_gas_state(1.2255421093407213, 1.4054670385611048,
                      {{-0.02560987224581189, 0.09537735743044283, 0.0}},
                      {{0.26639178822410614, 0.0}}, adiabatic_index),
      b_n, adiabatic_index};
  hllx::Context c{};
  state_and_flux_with_energy(make_not_null(&c.left_state),
                             make_not_null(&c.left_flux), face.left, b_n);
  state_and_flux_with_energy(make_not_null(&c.right_state),
                             make_not_null(&c.right_flux), face.right, b_n);
  const auto left_bounds = srmhd::fast_speed_bounds(face.left, b_n);
  const auto right_bounds = srmhd::fast_speed_bounds(face.right, b_n);
  const auto right_speeds = srmhd::magnetosonic_speeds(face.right, b_n);
  REQUIRE(left_bounds.has_value());
  REQUIRE(right_bounds.has_value());
  REQUIRE(right_speeds.has_value());
  c.left_fast_speed = std::min((*left_bounds)[0], (*right_bounds)[0]);
  c.right_fast_speed = std::max((*left_bounds)[1], (*right_bounds)[1]);
  const Approx speed_approx = Approx::custom().epsilon(1.0e-13).scale(1.0);
  CHECK(c.left_fast_speed == speed_approx(-0.8583192523242746));
  CHECK(c.right_fast_speed == speed_approx(0.8900152468311536));
  CHECK((*right_speeds)[2] == speed_approx(0.6190781082531773));
  for (size_t i = 0; i < srmhd::number_of_components; ++i) {
    gsl::at(c.left_jump, i) =
        c.left_fast_speed * gsl::at(c.left_state, i) - gsl::at(c.left_flux, i);
    gsl::at(c.right_jump, i) = c.right_fast_speed * gsl::at(c.right_state, i) -
                               gsl::at(c.right_flux, i);
  }
  c.left_slow_speed = shock_speed;
  c.right_slow_speed = 0.6190781082531773;
  c.normal_magnetic_field = b_n;
  c.adiabatic_index = adiabatic_index;
  // the total pressures ahead of and behind the shock, the field ahead of it
  // and behind it
  const hllx::Unknowns z{{3.0637499999999998, 3.4214310005465682,
                          3.4214310005465682, 0.5, 0.0, 0.26639178822410614,
                          0.0}};
  const hllx::SevenWaveFan fan = hllx::evaluate_fan(z, c);
  CHECK(hllx::is_admissible(fan, c, z));
  const double scale = face_scale(face);
  for (size_t i = 0; i < 7; ++i) {
    CAPTURE(i);
    const double residual_scale =
        i < 3 ? 1.0 : (i < 5 ? std::sqrt(scale) : scale);
    CHECK(gsl::at(fan.residual, i) ==
          Approx::custom().epsilon(1.0e-13).scale(residual_scale)(0.0));
  }
  srmhd::StateVector left_state{};
  srmhd::StateVector left_flux{};
  srmhd::StateVector right_state{};
  srmhd::StateVector right_flux{};
  srmhd::state_and_flux(make_not_null(&left_state), make_not_null(&left_flux),
                        face.left, b_n);
  srmhd::state_and_flux(make_not_null(&right_state), make_not_null(&right_flux),
                        face.right, b_n);
  const Approx flux_approx = Approx::custom().epsilon(1.0e-13).scale(scale);
  double hlld_error = 0.0;
  for (const double ray_speed :
       {c.left_fast_speed + 1.0e-3, shock_speed - 1.0e-3, shock_speed + 1.0e-3,
        c.right_fast_speed - 1.0e-3}) {
    CAPTURE(ray_speed);
    c.ray_speed = ray_speed;
    srmhd::StateVector flux = hllx::sample_fan(fan, c);
    flux[srmhd::energy_index] -= flux[srmhd::density_index];
    const bool upwind_left = ray_speed < shock_speed;
    const srmhd::StateVector upwind =
        srmhd::flux_on_ray(upwind_left ? left_state : right_state,
                           upwind_left ? left_flux : right_flux, ray_speed);
    srmhd::StateVector hlld_flux{};
    hlld::hlld_flux(make_not_null(&hlld_flux), face.left, face.right, b_n,
                    adiabatic_index, ray_speed);
    for (size_t i = 0; i < srmhd::number_of_components; ++i) {
      CAPTURE(i);
      CHECK(gsl::at(flux, i) == flux_approx(gsl::at(upwind, i)));
      hlld_error = std::max(
          hlld_error,
          std::abs(gsl::at(hlld_flux, i) - gsl::at(upwind, i)) / scale);
    }
  }
  // the test discriminates: the HLLD fan does not reproduce the shock
  CAPTURE(hlld_error);
  CHECK(hlld_error > 1.0e-3);
}

// Five faces whose seven-wave fan was evaluated exactly, at 30 digits in
// Mathematica from the two states and the kernel's outer and slow speeds: one
// admissible root on each, the ray w = 0 in a different region of the fan on
// each, and on two of them a slow speed set by the clamp. From the two states
// alone, as `hllx_flux` solves them: the outer and slow speeds, the HLLD root,
// the seven unknowns where the iteration ends, the rotational and contact
// speeds, and the flux of `hllx_flux` on w = 0, from the seven-wave fan.
void test_exact_faces() {
  struct ExactFace {
    double adiabatic_index;
    double normal_magnetic_field;
    std::array<double, 2> rho;
    std::array<double, 2> pressure;
    std::array<std::array<double, 3>, 2> velocity;
    std::array<std::array<double, 2>, 2> field;
    std::array<double, 2> outer_speeds;
    std::array<double, 2> slow_speeds;
    double hlld_root;
    hllx::Unknowns unknowns;
    // the left rotational, the contact and the right rotational speeds
    std::array<double, 3> wave_speeds;
    srmhd::StateVector flux;
  };
  const std::array<ExactFace, 5> exact_faces{
      {// w = 0 behind the left fast front
       {1.3333333333333333,
        1.8269700955426738,
        {{10.054296863290183, 9.361595184924944}},
        {{9.6264766216275, 9.199699653921542}},
        {{{{0.45126619136819446, -0.03444846457550386, -0.26006087330794436}},
          {{0.4267699189091695, -0.04855541449244978, -0.2546782620069575}}}},
        {{{{0.9720527312937778, -0.15141392986348629}},
          {{1.0617130676003117, -0.033636267671705286}}}},
        {{-0.16345440045796814, 0.8004081851105636}},
        {{0.24820940422081464, 0.6041793956263946}},
        11.80458278814884,
        {{11.749294437751628, 11.727360090561607, 11.764380210662429,
          1.0258369298218624, -0.06922992793729764, 1.1049994774336795,
          -0.1217779253922892}},
        {{0.2390847833272059, 0.44539483835372184, 0.6113788936394962}},
        {{5.302097321693307, 22.220950378927466, -2.7101021489589185,
          -7.659677845317158, 25.170245616660612, 0.4999579327879772,
          0.40692701113028024}}},
       // w = 0 behind the left rotational front
       {1.3333333333333333,
        1.440884193668178,
        {{6.384768692596489, 5.081100196321117}},
        {{0.4593117264562357, 0.33291408230584973}},
        {{{{0.2790524830198411, -0.21383593192079883, 0.2513719933985168}},
          {{0.3142958231604562, -0.19185098369684042, 0.2362861445904591}}}},
        {{{{0.29815430096785217, -1.2121226016383078}},
          {{0.16990840287791997, -0.8149036459091271}}}},
        {{-0.3084232780326018, 0.7301718241369636}},
        {{0.10536263110304714, 0.48150106749750254}},
        1.5391506765923766,
        {{1.6376082261304874, 1.5850972409167752, 1.582563083504594,
          0.2671402680214118, -0.9842715927623513, 0.27901801120282776,
          -1.0314990045808954}},
        {{-0.04659201933565909, 0.3402007916864132, 0.6873241128564818}},
        {{2.1040507631401417, 1.241655179281431, -1.175892876679411,
          2.3104806727096796, 1.839523055797282, 0.4028200128438937,
          -0.745366989426352}}},
       // w = 0 behind the left slow front
       {1.6666666666666667,
        -0.0950873659812376,
        {{0.20027472428590337, 0.24883200535661948}},
        {{0.02834605865865395, 0.02243254623102927}},
        {{{{0.10340281006624907, 0.23888772426798402, 0.07394140284159686}},
          {{0.1183778149754314, 0.341542195463042, 0.06364896522148342}}}},
        {{{{-0.024228328949477785, 0.07598326821380863}},
          {{-0.038214657651466026, 0.0758860462997822}}}},
        {{-0.3664873289153218, 0.5312656237244501}},
        {{-0.033972008912394686, 0.2524805025853977}},
        0.03177261653759018,
        {{0.03257826876937196, 0.03222660186635981, 0.032200328010280645,
          -0.04232942196230183, 0.05443576998267604, -0.0591210746281543,
          0.07680597638676478}},
        {{-0.04735365262903109, 0.13166673229685766, 0.2712494528675997}},
        {{0.025136684071568306, 0.028563897737419228, 0.005703440199522239,
          0.009090530256204944, 0.01038834072819038, 0.021408921588765173,
          0.016367293476258843}}},
       // w = 0 behind the right slow front (right of the contact)
       {1.3333333333333333,
        0.07517098148644766,
        {{0.45732941168130603, 0.6056268484823337}},
        {{0.017646003729453037, 0.018580290441249467}},
        {{{{-0.058217907405674556, 0.2362460246377678, -0.11577372647256302}},
          {{-0.04289439892891922, 0.17664284138759626, -0.2384989471282967}}}},
        {{{{0.07497644622173352, 0.09964945295553983}},
          {{0.01271523007921273, 0.11251495005770146}}}},
        {{-0.324757078288138, 0.2168881343837629}},
        {{-0.11937695408266706, 0.019998749895417063}},
        0.026132247023600372,
        {{0.02416896567460242, 0.024215610689783854, 0.024739048229336126,
          0.026696165200275394, 0.0737159754925656, 0.031327760657255344,
          0.08365415225788905}},
        {{-0.13583859792152866, -0.05054888031148668, 0.028274175216809125}},
        {{-0.03393414133177116, 0.02137698284396504, -0.008044366563277281,
          0.002967610237297877, -0.005218010312121227, -0.0137141175346195,
          0.01034805446196248}}},
       // w = 0 behind the right fast front
       {1.6666666666666667,
        -0.24516032077749333,
        {{0.15629442960965603, 0.14446860752945273}},
        {{0.11655877182820568, 0.11338426947293104}},
        {{{{-0.4389286150083539, -0.1815580467085505, 0.18768906957455497}},
          {{-0.44741349933477453, -0.16944470827284605, 0.18532344735612216}}}},
        {{{{-0.4579008716022991, -0.28759858855487785}},
          {{-0.4141754023264632, -0.3071169077845767}}}},
        {{-0.9162550552791057, 0.5457867817747026}},
        {{-0.6021312267726213, -0.23683756549808405}},
        0.25066237948767345,
        {{0.25072678083365973, 0.25095828065851467, 0.25079481219430205,
          -0.44619123270750943, -0.29987223935886187, -0.4391673609228094,
          -0.29581535470053255}},
        {{-0.6178588399280641, -0.4335610015909245, -0.17804475088478297}},
        {{-0.07396170595896479, 0.3537584311996972, -0.03613187974555315,
          -0.14151679860187466, -0.297077438194996, 0.14035637705688522,
          0.1800254883990598}}}}};
  const double tolerance = 1.0e-10;
  const Approx speed_approx = Approx::custom().epsilon(tolerance).scale(1.0);
  const Approx pressure_approx = Approx::custom().epsilon(tolerance).scale(0.0);
  for (size_t index = 0; index < exact_faces.size(); ++index) {
    CAPTURE(index);
    const ExactFace& e = gsl::at(exact_faces, index);
    const Face face{ideal_gas_state(e.rho[0], e.pressure[0], e.velocity[0],
                                    e.field[0], e.adiabatic_index),
                    ideal_gas_state(e.rho[1], e.pressure[1], e.velocity[1],
                                    e.field[1], e.adiabatic_index),
                    e.normal_magnetic_field, e.adiabatic_index};
    const auto problem = seven_wave_problem(face, 0.0);
    REQUIRE(problem.has_value());
    const hllx::Context& c = problem->context;
    CHECK(c.left_fast_speed == speed_approx(e.outer_speeds[0]));
    CHECK(c.right_fast_speed == speed_approx(e.outer_speeds[1]));
    CHECK(c.left_slow_speed == speed_approx(e.slow_speeds[0]));
    CHECK(c.right_slow_speed == speed_approx(e.slow_speeds[1]));
    CHECK(problem->seed[0] == pressure_approx(e.hlld_root));
    std::array<double, 7> row{};
    std::array<double, 7> column{};
    hllx::SevenWaveFan fan{};
    hllx::scales(make_not_null(&row), make_not_null(&column),
                 make_not_null(&fan), c, problem->seed);
    hllx::Unknowns z = problem->seed;
    size_t steps = 0;
    REQUIRE(hllx::newton(make_not_null(&z), make_not_null(&fan),
                         make_not_null(&steps), c, row, column));
    const double scale = face_scale(face);
    const Approx field_approx =
        Approx::custom().epsilon(tolerance).scale(std::sqrt(scale));
    for (size_t k = 0; k < 7; ++k) {
      CAPTURE(k);
      CHECK(gsl::at(z, k) ==
            (k < 3 ? pressure_approx : field_approx)(gsl::at(e.unknowns, k)));
    }
    CHECK(fan.left_rotational_speed == speed_approx(e.wave_speeds[0]));
    CHECK(fan.contact_speed == speed_approx(e.wave_speeds[1]));
    CHECK(fan.right_rotational_speed == speed_approx(e.wave_speeds[2]));
    srmhd::StateVector flux{};
    const auto result =
        hllx::hllx_flux(make_not_null(&flux), face.left, face.right,
                        e.normal_magnetic_field, e.adiabatic_index, 0.0);
    CHECK(result.outcome == hllx::Outcome::SevenWave);
    const Approx flux_approx = Approx::custom().epsilon(tolerance).scale(scale);
    for (size_t i = 0; i < srmhd::number_of_components; ++i) {
      CAPTURE(i);
      CHECK(gsl::at(flux, i) == flux_approx(gsl::at(e.flux, i)));
    }
  }
}

// On field-aligned faces (B^t = v^t = 0), `field_aligned_flux` against the
// reference's field-aligned flux with the acoustic speeds of its
// documentation, on a ray inside each region between the outer speeds, the
// acoustic speeds and the reference's contact speed.
void test_reference_field_aligned(
    const gsl::not_null<std::mt19937*> generator) {
  INFO("field-aligned faces");
  size_t rays_compared = 0;
  for (size_t sample = 0; sample < 20; ++sample) {
    const Face face = aligned_face(generator);
    const double b_n = face.normal_magnetic_field;
    INFO("face " << describe(face));
    srmhd::StateVector left_state{};
    srmhd::StateVector left_flux{};
    srmhd::StateVector right_state{};
    srmhd::StateVector right_flux{};
    srmhd::state_and_flux(make_not_null(&left_state), make_not_null(&left_flux),
                          face.left, b_n);
    srmhd::state_and_flux(make_not_null(&right_state),
                          make_not_null(&right_flux), face.right, b_n);
    const auto left_bounds = srmhd::fast_speed_bounds(face.left, b_n);
    const auto right_bounds = srmhd::fast_speed_bounds(face.right, b_n);
    REQUIRE(left_bounds.has_value());
    REQUIRE(right_bounds.has_value());
    const double left_speed = std::min((*left_bounds)[0], (*right_bounds)[0]);
    const double right_speed = std::max((*left_bounds)[1], (*right_bounds)[1]);
    const auto acoustic = [](const srmhd::PrimitiveState& state,
                             const double sign) {
      const double v = state.velocity[0];
      const double c_s = std::sqrt(state.sound_speed_squared);
      return (v + sign * c_s) / (1.0 + sign * v * c_s);
    };
    const double left_acoustic_speed =
        std::min(acoustic(face.left, -1.0), acoustic(face.right, -1.0));
    const double right_acoustic_speed =
        std::max(acoustic(face.left, 1.0), acoustic(face.right, 1.0));
    // the reference's contact speed, then its flux on each of `rays`
    const auto call_reference = [&](const std::vector<double>& rays) {
      auto values = pypp::call<std::vector<double>>(
          "KernelReference", "field_aligned_fluxes", reference_state(face.left),
          reference_state(face.right), b_n, left_speed, right_speed,
          left_acoustic_speed, right_acoustic_speed, rays);
      REQUIRE(values.size() == 1 + srmhd::number_of_components * rays.size());
      return values;
    };
    const double contact_speed = call_reference({})[0];
    REQUIRE(std::isfinite(contact_speed));
    const std::vector<double> rays = midpoint_rays(
        std::array<double, 5>{{left_speed, left_acoustic_speed, contact_speed,
                               right_acoustic_speed, right_speed}});
    const auto expected = call_reference(rays);
    const Approx flux_approx = Approx::custom()
                                   .epsilon(field_aligned_flux_tolerance)
                                   .scale(face_scale(face));
    for (size_t ray = 0; ray < rays.size(); ++ray) {
      const double ray_speed = rays[ray];
      CAPTURE(ray_speed);
      const auto flux = hllx::field_aligned_flux(
          face.left, face.right, left_state, left_flux, right_state, right_flux,
          left_speed, right_speed, b_n, ray_speed);
      REQUIRE(flux.has_value());
      ++rays_compared;
      const size_t offset = 1 + srmhd::number_of_components * ray;
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        CAPTURE(i);
        CHECK(gsl::at(*flux, i) == flux_approx(expected[offset + i]));
      }
    }
  }
  CHECK(rays_compared >= 60);
}

// The outer speeds of a face as `hllx_flux` takes them, then the acoustic
// speeds as the documentation of `field_aligned_flux` gives them.
std::array<double, 4> field_aligned_speeds(const Face& face) {
  const auto left_bounds =
      srmhd::fast_speed_bounds(face.left, face.normal_magnetic_field);
  const auto right_bounds =
      srmhd::fast_speed_bounds(face.right, face.normal_magnetic_field);
  REQUIRE(left_bounds.has_value());
  REQUIRE(right_bounds.has_value());
  const auto acoustic = [](const srmhd::PrimitiveState& state,
                           const double sign) {
    const double v = state.velocity[0];
    const double c_s = std::sqrt(state.sound_speed_squared);
    return (v + sign * c_s) / (1.0 + sign * v * c_s);
  };
  return {{std::min((*left_bounds)[0], (*right_bounds)[0]),
           std::max((*left_bounds)[1], (*right_bounds)[1]),
           std::min(acoustic(face.left, -1.0), acoustic(face.right, -1.0)),
           std::max(acoustic(face.left, 1.0), acoustic(face.right, 1.0))}};
}

// `field_aligned_flux` of a face on a ray, with the face's own states.
std::optional<srmhd::StateVector> branch_flux(const Face& face,
                                              const double left_speed,
                                              const double right_speed,
                                              const double ray_speed) {
  srmhd::StateVector left_state{};
  srmhd::StateVector left_flux{};
  srmhd::StateVector right_state{};
  srmhd::StateVector right_flux{};
  srmhd::state_and_flux(make_not_null(&left_state), make_not_null(&left_flux),
                        face.left, face.normal_magnetic_field);
  srmhd::state_and_flux(make_not_null(&right_state), make_not_null(&right_flux),
                        face.right, face.normal_magnetic_field);
  return hllx::field_aligned_flux(
      face.left, face.right, left_state, left_flux, right_state, right_flux,
      left_speed, right_speed, face.normal_magnetic_field, ray_speed);
}

// A face of two different states with a transverse field and velocity of
// random directions on both sides, at 0.1 to 0.99 of the limits of the gates
// with `tolerance` and `pressure_tolerance`: rho 0.5-1.5, p = rho T with T
// 0.1-0.5, |v^n| < 0.3, Gamma 5/3, and (B^n)^2 between 1.05 and 3.05 times
// the larger of the two sides' rho h c_s^2 / (1 - c_s^2), so that v_A > c_s
// on both.
Face transverse_face(const gsl::not_null<std::mt19937*> generator,
                     const double tolerance, const double pressure_tolerance) {
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  const double adiabatic_index = 5.0 / 3.0;
  const auto side = [&generator, &unit, &adiabatic_index]() {
    const double rho = 0.5 + unit(*generator);
    return ideal_gas_state(rho, rho * (0.1 + 0.4 * unit(*generator)),
                           {{0.3 * (2.0 * unit(*generator) - 1.0), 0.0, 0.0}},
                           {{0.0, 0.0}}, adiabatic_index);
  };
  Face face{side(), side(), 0.0, adiabatic_index};
  const auto needed = [](const srmhd::PrimitiveState& state) {
    const double rho_h =
        state.rest_mass_density * (1.0 + state.specific_internal_energy) +
        state.pressure;
    return rho_h * state.sound_speed_squared /
           (1.0 - state.sound_speed_squared);
  };
  const double b_n = (unit(*generator) < 0.5 ? -1.0 : 1.0) *
                     std::sqrt((1.05 + 2.0 * unit(*generator)) *
                               std::max(needed(face.left), needed(face.right)));
  face.normal_magnetic_field = b_n;
  for (srmhd::PrimitiveState* state : {&face.left, &face.right}) {
    const double pressure_limit =
        std::sqrt(2.0 * pressure_tolerance * state->pressure);
    const double b_t = (0.1 + 0.89 * unit(*generator)) *
                       std::min(tolerance * std::abs(b_n), pressure_limit);
    const double v_t =
        (0.1 + 0.89 * unit(*generator)) * pressure_limit / std::abs(b_n);
    const double b_angle = 2.0 * std::numbers::pi * unit(*generator);
    const double v_angle = 2.0 * std::numbers::pi * unit(*generator);
    state->transverse_magnetic_field = {
        {b_t * std::cos(b_angle), b_t * std::sin(b_angle)}};
    state->velocity[1] = v_t * std::cos(v_angle);
    state->velocity[2] = v_t * std::sin(v_angle);
  }
  return face;
}

// The jump conditions of D, S_n and tau across the two acoustic waves and the
// contact of a field-aligned fan, from its F - w U alone. In each of the four
// regions between (lambda_L, lambda_sL, lambda*, lambda_sR, lambda_R) the
// flux on a ray w is F_k - w U_k, so two rays in it, a quarter and three
// quarters across (`rays`, in that order), give U_k and F_k; across a wave of
// speed s, F_{k+1} - F_k = s (U_{k+1} - U_k). Round-off in U_k grows as one
// over the distance between the two rays, and so does the tolerance.
void check_field_aligned_jumps(const std::array<srmhd::StateVector, 8>& fluxes,
                               const std::vector<double>& rays,
                               const std::array<double, 3>& wave_speeds,
                               const double scale) {
  constexpr std::array<size_t, 3> components{{srmhd::density_index,
                                              srmhd::normal_momentum_index,
                                              srmhd::energy_index}};
  std::array<std::array<double, 3>, 4> u{};
  std::array<std::array<double, 3>, 4> f{};
  std::array<double, 4> separation{};
  for (size_t k = 0; k < 4; ++k) {
    const double w1 = rays[2 * k];
    const double w2 = rays[2 * k + 1];
    gsl::at(separation, k) = w2 - w1;
    for (size_t c = 0; c < 3; ++c) {
      const double g1 = gsl::at(gsl::at(fluxes, 2 * k), gsl::at(components, c));
      const double g2 =
          gsl::at(gsl::at(fluxes, 2 * k + 1), gsl::at(components, c));
      gsl::at(gsl::at(u, k), c) = (g1 - g2) / (w2 - w1);
      gsl::at(gsl::at(f, k), c) = g1 + w1 * gsl::at(gsl::at(u, k), c);
    }
  }
  for (size_t k = 0; k < 3; ++k) {
    CAPTURE(k);
    const double s = gsl::at(wave_speeds, k);
    const Approx jump_approx =
        Approx::custom()
            .epsilon(field_aligned_jump_tolerance)
            .scale(scale * (1.0 + 1.0 / gsl::at(separation, k) +
                            1.0 / gsl::at(separation, k + 1)));
    for (size_t c = 0; c < 3; ++c) {
      CAPTURE(c);
      CHECK(
          gsl::at(gsl::at(f, k + 1), c) - gsl::at(gsl::at(f, k), c) -
              s * (gsl::at(gsl::at(u, k + 1), c) - gsl::at(gsl::at(u, k), c)) ==
          jump_approx(0.0));
    }
  }
}

// The field-aligned branch with a transverse field and velocity on both
// sides against the reference, on two rays in each region between the outer
// speeds, the acoustic speeds and the reference's contact speed: on faces
// inside the gates, where `hllx_flux` takes the branch, and on faces that
// only the fallback gates admit (B^t up to 5 % of B^n), through
// `field_aligned_flux` itself. Faces whose reference contact speed is not
// strictly between the acoustic speeds would not be compared; on these
// ranges there are none. On each face the fan conserves D, S_n and E: the
// jump conditions across its three waves (check_field_aligned_jumps).
void test_reference_field_aligned_transverse(
    const gsl::not_null<std::mt19937*> generator) {
  INFO("faces with a transverse field and velocity");
  size_t rays_compared = 0;
  size_t fallback_faces = 0;
  size_t outside_fan = 0;
  for (size_t sample = 0; sample < 40; ++sample) {
    const bool fallback = sample % 2 == 1;
    const Face face = transverse_face(
        generator,
        fallback ? hllx::fallback_field_aligned_tolerance
                 : hllx::field_aligned_tolerance,
        fallback ? hllx::fallback_field_aligned_pressure_tolerance
                 : hllx::field_aligned_pressure_tolerance);
    const double b_n = face.normal_magnetic_field;
    INFO("face " << describe(face));
    const bool inside_gates = hllx::takes_field_aligned_branch(
        face.left, face.right, b_n, hllx::field_aligned_tolerance,
        hllx::field_aligned_pressure_tolerance);
    if (fallback) {
      REQUIRE(hllx::takes_field_aligned_branch(
          face.left, face.right, b_n, hllx::fallback_field_aligned_tolerance,
          hllx::fallback_field_aligned_pressure_tolerance));
      if (inside_gates) {
        continue;
      }
      ++fallback_faces;
    } else {
      REQUIRE(inside_gates);
    }
    const auto [left_speed, right_speed, left_acoustic_speed,
                right_acoustic_speed] = field_aligned_speeds(face);
    // the reference's contact speed, then its flux on each of `rays`
    const auto call_reference = [&](const std::vector<double>& rays) {
      auto values = pypp::call<std::vector<double>>(
          "KernelReference", "field_aligned_fluxes", reference_state(face.left),
          reference_state(face.right), b_n, left_speed, right_speed,
          left_acoustic_speed, right_acoustic_speed, rays);
      REQUIRE(values.size() == 1 + srmhd::number_of_components * rays.size());
      return values;
    };
    const double contact_speed = call_reference({})[0];
    REQUIRE(std::isfinite(contact_speed));
    if (contact_speed <= left_acoustic_speed or
        contact_speed >= right_acoustic_speed) {
      ++outside_fan;
      continue;
    }
    const std::array<double, 5> wave_speeds{
        {left_speed, left_acoustic_speed, contact_speed, right_acoustic_speed,
         right_speed}};
    std::vector<double> rays{};
    for (size_t k = 0; k < 4; ++k) {
      for (const double fraction : {0.25, 0.75}) {
        rays.push_back(
            gsl::at(wave_speeds, k) +
            fraction * (gsl::at(wave_speeds, k + 1) - gsl::at(wave_speeds, k)));
      }
    }
    const auto expected = call_reference(rays);
    const double scale = face_scale(face);
    const Approx flux_approx = Approx::custom()
                                   .epsilon(field_aligned_transverse_tolerance)
                                   .scale(scale);
    std::array<srmhd::StateVector, 8> fluxes{};
    for (size_t ray = 0; ray < rays.size(); ++ray) {
      const double ray_speed = rays[ray];
      CAPTURE(ray_speed);
      const auto flux = branch_flux(face, left_speed, right_speed, ray_speed);
      REQUIRE(flux.has_value());
      gsl::at(fluxes, ray) = *flux;
      ++rays_compared;
      const size_t offset = 1 + srmhd::number_of_components * ray;
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        CAPTURE(i);
        CHECK(gsl::at(*flux, i) == flux_approx(expected[offset + i]));
      }
    }
    if (inside_gates) {
      srmhd::StateVector flux{};
      CHECK(hllx::hllx_flux(make_not_null(&flux), face.left, face.right, b_n,
                            face.adiabatic_index, rays[2])
                .outcome == hllx::Outcome::FieldAligned);
    }
    check_field_aligned_jumps(
        fluxes, rays,
        {{left_acoustic_speed, contact_speed, right_acoustic_speed}}, scale);
  }
  CAPTURE(fallback_faces);
  CHECK(outside_fan == 0);
  CHECK(fallback_faces >= 5);
  // eight rays on each of at least 25 faces
  CHECK(rays_compared >= 200);
}

// The check of the contact speed: two faces inside the gates, from a set of
// extreme faces with B^t and v^t at the gates' limits, on which the contact
// equation's root lies below the left acoustic speed (in the reference,
// which evaluates the formulas as written: 0.6005 against 0.6139, and 0.6229
// against 0.6330). `field_aligned_flux` gives no flux there, and `hllx_flux`
// goes on as for a face outside the gates: these find no HLLD fan, and take
// the HLL flux.
void test_field_aligned_check() {
  INFO("faces whose contact speed is outside the acoustic fan");
  const std::array<Face, 2> faces{
      {{{0.3548820813939632,
         0.08752918006572526,
         0.020708358402954385,
         0.08487317833536201,
         {{0.8988300849243088, 0.000330324189765482, -5.422977426255325e-05}},
         {{0.01697465277361611, 0.011226234027754828}}},
        {3.765689403612721,
         42.985184818685994,
         107.91256998937351,
         0.657489236269985,
         {{0.9512373872201121, -0.015889096665455665, -0.018206098020233093}},
         {{-0.6047417467057958, -0.06243580252965587}}},
        -60.795625696716094,
        5.0 / 3.0},
       {{0.1479893638186283,
         0.09339679128035584,
         0.009214487816187382,
         0.08979638830642106,
         {{0.9277439808519292, -0.00017733325963967966,
           -0.0002508094937268381}},
         {{0.006644708457222771, 0.011837973030619741}}},
        {2.5397517758457813,
         31.834316202051816,
         53.90084073799816,
         0.6543340496474525,
         {{0.9536262701288631, -0.023488747359164272, 0.00044802878944898513}},
         {{0.23954719317608753, 0.3713995807551417}}},
        44.19507967345209,
        5.0 / 3.0}}};
  for (const Face& face : faces) {
    INFO("face " << describe(face));
    const double b_n = face.normal_magnetic_field;
    CHECK(hllx::takes_field_aligned_branch(
        face.left, face.right, b_n, hllx::field_aligned_tolerance,
        hllx::field_aligned_pressure_tolerance));
    const auto [left_speed, right_speed, left_acoustic_speed,
                right_acoustic_speed] = field_aligned_speeds(face);
    const double contact_speed = pypp::call<std::vector<double>>(
        "KernelReference", "field_aligned_fluxes", reference_state(face.left),
        reference_state(face.right), b_n, left_speed, right_speed,
        left_acoustic_speed, right_acoustic_speed, std::vector<double>{})[0];
    CHECK(contact_speed < left_acoustic_speed);
    srmhd::StateVector left_state{};
    srmhd::StateVector left_flux{};
    srmhd::StateVector right_state{};
    srmhd::StateVector right_flux{};
    srmhd::state_and_flux(make_not_null(&left_state), make_not_null(&left_flux),
                          face.left, b_n);
    srmhd::state_and_flux(make_not_null(&right_state),
                          make_not_null(&right_flux), face.right, b_n);
    const srmhd::StateVector hll_state =
        srmhd::hll_state(left_state, left_flux, right_state, right_flux,
                         left_speed, right_speed);
    const srmhd::StateVector hll_flux =
        srmhd::hll_flux(left_state, left_flux, right_state, right_flux,
                        left_speed, right_speed);
    const Approx flux_approx =
        Approx::custom().epsilon(1.0e-14).scale(face_scale(face));
    for (const double ray_speed :
         {left_speed + 0.5 * (left_acoustic_speed - left_speed), 0.0,
          0.5 * (left_acoustic_speed + right_acoustic_speed),
          0.5 * (right_acoustic_speed + right_speed)}) {
      CAPTURE(ray_speed);
      CHECK_FALSE(
          branch_flux(face, left_speed, right_speed, ray_speed).has_value());
      srmhd::StateVector flux{};
      const auto result =
          hllx::hllx_flux(make_not_null(&flux), face.left, face.right, b_n,
                          face.adiabatic_index, ray_speed);
      CHECK(result.outcome == hllx::Outcome::Hll);
      const srmhd::StateVector expected =
          srmhd::flux_on_ray(hll_state, hll_flux, ray_speed);
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        CAPTURE(i);
        CHECK(gsl::at(flux, i) == flux_approx(gsl::at(expected, i)));
      }
    }
  }
}

// Five faces inside the gates whose field-aligned flux was evaluated at 30
// digits in Mathematica, independently of the kernel, from the two states and
// the outer and acoustic speeds below (the kernel's acoustic speeds agree to
// an ulp): two of identical states, one with transverse parts of random
// sizes, one with them at the gates' limits, and one with v^t = 0 on both
// sides but a transverse field. F - w U on five rays each, rounded to double.
void test_exact_field_aligned_faces() {
  INFO("field-aligned faces evaluated at 30 digits");
  struct ExactFace {
    Face face;
    std::array<double, 2> outer_speeds;
    std::array<double, 2> acoustic_speeds;
    std::array<double, 5> rays;
    std::array<srmhd::StateVector, 5> fluxes;
  };
  const std::array<ExactFace, 5> exact_faces{
      {// fa-identical-base
       {{{1.200818468413328,
          0.27655592636082726,
          0.22139564261549183,
          0.21033525874308007,
          {{-0.10891420751916354, 0.02274272126081628, -0.06906285993555072}},
          {{0.0010203249546243062, 0.009094576122747436}}},
         {1.200818468413328,
          0.27655592636082726,
          0.22139564261549183,
          0.21033525874308007,
          {{-0.10891420751916354, 0.02274272126081628, -0.06906285993555072}},
          {{0.0010203249546243062, 0.009094576122747436}}},
         -0.9151632533760392,
         5.0 / 3.0},
        {{-0.7350502692365293, 0.6174849509209933}},
        {{-0.5405372754759881, 0.368095604003073}},
        {{-0.6378, -0.3247, 0.0, 0.1296, 0.4928}},
        {{{{0.6406125829085765, -0.2982254717665871, 0.034470774018835616,
            -0.09434910328302851, 0.43019998926645525, 0.02135293815188749,
            -0.05839379948611574}},
          {{0.26137040518276256, -0.23718175083131146, 0.015828088330311896,
            -0.03735861821457283, 0.1880637767707607, 0.02103347440859462,
            -0.061241311270147966}},
          {{-0.13192226523426634, -0.17387642924816232, -0.003505287725464693,
            0.021743299708542975, -0.06304330785827797, 0.02070217489582811,
            -0.06419432013720405}},
          {{-0.2889001835774968, -0.14860889097536858, -0.011221966311324397,
            0.045333101257159565, -0.1632696034170196, 0.0205699407817088,
            -0.06537297720271212}},
          {{-0.7288259547369206, -0.07779739482815648, -0.032847719879104065,
            0.11144279201686286, -0.4441507033162092, 0.02019935875818925,
            -0.06867612725049399}}}}},
       // fa-identical-hot
       {{{0.5534550561819908,
          5.958438159522723,
          2.1984851508903778,
          0.6056765360485701,
          {{-0.5523274282330536, 0.024673850426929687, -0.009939981867628567}},
          {{0.00966893079291458, 0.07823307311591467}}},
         {0.5534550561819908,
          5.958438159522723,
          2.1984851508903778,
          0.6056765360485701,
          {{-0.5523274282330536, 0.024673850426929687, -0.009939981867628567}},
          {{0.00966893079291458, 0.07823307311591467}}},
         7.882830687174517,
         5.0 / 3.0},
        {{-0.994870636911993, 0.9400207851592653}},
        {{-0.9305728642696756, 0.39625506384338205}},
        {{-0.9627, -0.7415, -0.078, 0.0, 0.6681}},
        {{{{0.27259004707274653, -30.821720146587722, 1.5287887495909664,
            -0.918566067885756, 31.12126382654592, -0.1905319213204304,
            0.11045990150791019}},
          {{0.12565791134820162, -29.75723859182124, 1.1327347566147954,
            -0.8381199240112839, 22.949091327793543, -0.19267068881182312,
            0.09315474573466986}},
          {{-0.3150720708092829, -26.564275157881077, -0.055248174396459404,
            -0.5968178604456765, -1.5637316962670542, -0.19908602439292195,
            0.04124710172226048}},
          {{-0.3668835834065456, -26.188915477628882, -0.19490554985821956,
            -0.5684507753543165, -4.445420009570334, -0.19984020099476926,
            0.035144922019219135}},
          {{-0.8106691163069456, -22.973815447161027, -1.391124685063373,
            -0.3254757811294753, -29.128188754671893, -0.2063000136575155,
            -0.017122594129523452}}}}},
       // fa-uniform-base
       {{{0.9267104546099031,
          0.6690397859967391,
          0.4133374428221003,
          0.3514677230135102,
          {{-0.015759739046835187, 0.012021279066344566,
            -0.007599434494601303}},
          {{0.009019222588612246, 0.008719154976250743}}},
         {1.2262378993465075,
          0.24773974726440484,
          0.202525244846759,
          0.19482374401172312,
          {{-0.19640255241137128, 0.005120380224989768, 0.03442944832790728}},
          {{-0.0012323108302785006, -3.5898367136288406e-05}}},
         1.761196395710885,
         5.0 / 3.0},
        {{-0.8918855148151456, 0.8613270929005186}},
        {{-0.6029732231338949, 0.5825300396728317}},
        {{-0.7474, -0.3173, 0.0, 0.2755, 0.7219}},
        {{{{0.6781714989228232, -1.1598432445799582, 0.03337537920294671,
            -0.05815112582545632, 1.6069659322843293, -0.01281203600347941,
            0.01429653374558416}},
          {{0.2724308446906881, -1.1370877753886905, 0.01885999748799906,
            -0.08474420635166303, 0.6642292468597867, -0.011449199798607649,
            -0.00572711756906687}},
          {{-0.04930555675482251, -1.1163261286922679, 0.008151486401849584,
            -0.10436286352665815, -0.02940302422696124, -0.01044378727173992,
            -0.020499274188780364}},
          {{-0.48697954383405434, -1.0946419146317865, -0.0011463226250466678,
            -0.12139702694207305, -0.5911876510956254, -0.009570824299309857,
            -0.033325398199908846}},
          {{-1.149149180206174, -1.0210883861210585, -0.016211810645396892,
            -0.14899793637452755, -1.4825171933961383, -0.008156339105506661,
            -0.05410790912029997}}}}},
       // fa-limit-hot
       {{{1.284287085949034,
          1.4432232419001034,
          1.2356753144758679,
          0.47089755451227566,
          {{0.53592166686923, 0.0597843622255726, -0.010550164198918842}},
          {{-0.021773265349240626, 0.014017480769145375}}},
         {1.356630221072696,
          1.8411054123219086,
          1.6651328283576055,
          0.502806475303799,
          {{-0.6002353999120845, -0.016565543522064023, -0.06849774857065548}},
          {{-0.025611108290031017, -0.003825700359163988}}},
         2.5895266988832777,
         5.0 / 3.0},
        {{-0.9684716536556821, 0.9650038536024839}},
        {{-0.9184241761789018, 0.8935349707162541}},
        {{-0.9434, -0.5109, 0.0, 0.395, 0.9293}},
        {{{{2.2561617298494445, 2.7912243986724716, 1.0209693247757967,
            -0.20051685845625142, 8.883127530369004, -0.18406045522225042,
            0.05015774497633884}},
          {{1.108960162781298, 3.473751937779318, 0.888644330058588,
            0.16024009529925237, 4.139132018219875, -0.12354029209340078,
            0.08034636988384124}},
          {{-0.26388438933807584, 4.4349204807327895, 0.7323325617325257,
            0.5863920667991065, -1.631947097487508, -0.052049537544200115,
            0.116007337433536}},
          {{-1.2716519830872872, 5.183773918028895, 0.6114808324532252,
            0.9158695158937284, -6.202874318251421, 0.0032232125965989903,
            0.14357845151090814}},
          {{-2.6044695674252263, 6.315659726733323, 0.448009746493908,
            1.3615398983019729, -12.283009021348542, 0.0779883528503432,
            0.18087274581860416}}}}},
       // fa-vt-zero-base
       {{{0.7876967764935707,
          0.6670531817129225,
          0.3502904273233662,
          0.3509735246793335,
          {{-0.5529485878092946, 0.0, 0.0}},
          {{0.009107714532811343, 0.015905955740192188}}},
         {0.9050453229592719,
          0.16853154654485805,
          0.10168579198101109,
          0.14619356208389653,
          {{-0.24666801975225816, -0.0, -0.0}},
          {{-0.013626763306381514, -0.015016745822107953}}},
         2.270939152143736,
         5.0 / 3.0},
        {{-0.9755172374845011, 0.868349286653219}},
        {{-0.8627546439522193, 0.14981425534109566}},
        {{-0.9191, -0.5727, -0.0664, 0.0, 0.5091}},
        {{{{0.3461485423083603, -2.713345864256399, -0.00808525561664705,
            -0.014861171994434789, 2.5791917664157307, 0.004195773919438318,
            0.007028021377069559}},
          {{0.14646240468919539, -2.566137359558157, 0.0007632930592851525,
            -0.003956722262348771, 1.5383341406961193, 0.006327197835501633,
            0.008910923053740617}},
          {{-0.18511441119398694, -2.4247642284431175, 0.013696376762011693,
            0.011981276869738842, 0.10717381793674563, 0.00944249786062535,
            0.011662981711069012}},
          {{-0.24197803249955468, -2.403629025079678, 0.015392518886959437,
            0.01407150626411099, -0.07632322297393655, 0.009851061798346494,
            0.012023907436620277}},
          {{-0.7058139336529367, -2.2465117913677166, 0.028397126655195823,
            0.030097647599575745, -1.4882800467701311, 0.012983590423253633,
            0.01479118585345987}}}}}}};
  for (const ExactFace& e : exact_faces) {
    INFO("face " << describe(e.face));
    const auto speeds = field_aligned_speeds(e.face);
    const Approx speed_approx = Approx::custom().epsilon(1.0e-15).scale(1.0);
    CHECK(speeds[2] == speed_approx(e.acoustic_speeds[0]));
    CHECK(speeds[3] == speed_approx(e.acoustic_speeds[1]));
    const Approx flux_approx = Approx::custom()
                                   .epsilon(field_aligned_exact_tolerance)
                                   .scale(face_scale(e.face));
    for (size_t ray = 0; ray < e.rays.size(); ++ray) {
      const double ray_speed = gsl::at(e.rays, ray);
      CAPTURE(ray_speed);
      const auto flux =
          branch_flux(e.face, e.outer_speeds[0], e.outer_speeds[1], ray_speed);
      REQUIRE(flux.has_value());
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        CAPTURE(i);
        CHECK(gsl::at(*flux, i) ==
              flux_approx(gsl::at(gsl::at(e.fluxes, ray), i)));
      }
    }
  }
}

// The tests against the reference, with a generator of their own.
void test_against_reference() {
  const pypp::SetupLocalPythonEnvironment local_python_env{
      "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections"};
  const ScopedFpeState disable_fpes(false);
  MAKE_GENERATOR(generator);
  test_slow_shock();
  test_exact_faces();
  for (const Family& family : families) {
    test_reference_seven_wave_family(make_not_null(&generator), family);
  }
  test_reference_field_aligned(make_not_null(&generator));
  test_reference_field_aligned_transverse(make_not_null(&generator));
  test_field_aligned_check();
  test_exact_field_aligned_faces();
}
}  // namespace

SPECTRE_TEST_CASE("Unit.GrMhd.ValenciaDivClean.BoundaryCorrections.HllxKernel",
                  "[Unit][GrMhd]") {
  MAKE_GENERATOR(generator);
  test_region_maps(make_not_null(&generator));
  test_residual_column(make_not_null(&generator));
  test_five_wave_part(make_not_null(&generator));
  test_vanishing_field(make_not_null(&generator));
  test_field_aligned_branch(make_not_null(&generator));
  test_transverse_velocity_condition(make_not_null(&generator));
  test_gate_conditions();
  test_integral_consistency(make_not_null(&generator));
  test_isolated_waves();
  test_uniform_state(make_not_null(&generator));
  test_clamp();
  test_against_reference();
}
