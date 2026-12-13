// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <random>
#include <vector>

#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/HlldKernel.hpp"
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

namespace helpers = TestHelpers::grmhd::ValenciaDivClean::BoundaryCorrections;
using helpers::describe;
using helpers::Face;
using helpers::ideal_gas_state;
using helpers::is_genuine_root;
using helpers::midpoint_rays;
using helpers::random_face;
using helpers::reference_state;

// The left-going Alfven speed of a state along the normal,
// v_n - (|B^n| / W) / (sqrt(w) W - sign(B^n) b^0), with w = rho h + b^2.
double left_going_alfven_speed(const srmhd::PrimitiveState& state,
                               const double b_n) {
  const auto& v = state.velocity;
  const auto& b_t = state.transverse_magnetic_field;
  const double v_squared = square(v[0]) + square(v[1]) + square(v[2]);
  const double lorentz_factor = 1.0 / std::sqrt(1.0 - v_squared);
  const double b_dot_v = b_n * v[0] + b_t[0] * v[1] + b_t[1] * v[2];
  const double total_enthalpy =
      state.rest_mass_density * (1.0 + state.specific_internal_energy) +
      state.pressure +
      (square(b_n) + square(b_t[0]) + square(b_t[1])) * (1.0 - v_squared) +
      square(b_dot_v);
  const double sign = b_n > 0.0 ? 1.0 : -1.0;
  return v[0] - std::abs(b_n) / lorentz_factor /
                    (std::sqrt(total_enthalpy) * lorentz_factor -
                     sign * lorentz_factor * b_dot_v);
}

// The two input states of a face as the kernel prepares them.
struct Setup {
  srmhd::StateVector left_state{};
  srmhd::StateVector left_flux{};
  srmhd::StateVector right_state{};
  srmhd::StateVector right_flux{};
  double left_total_pressure = 0.0;
  double right_total_pressure = 0.0;
  double left_speed = -1.0;
  double right_speed = 1.0;
  hlld::JumpVector left_jump{};
  hlld::JumpVector right_jump{};
  double scale = 0.0;
};

Setup setup(const Face& face) {
  Setup result{};
  result.left_total_pressure = srmhd::state_and_flux(
      make_not_null(&result.left_state), make_not_null(&result.left_flux),
      face.left, face.normal_magnetic_field);
  result.right_total_pressure = srmhd::state_and_flux(
      make_not_null(&result.right_state), make_not_null(&result.right_flux),
      face.right, face.normal_magnetic_field);
  const auto left_speeds =
      srmhd::fast_speed_bounds(face.left, face.normal_magnetic_field);
  const auto right_speeds =
      srmhd::fast_speed_bounds(face.right, face.normal_magnetic_field);
  REQUIRE(left_speeds.has_value());
  REQUIRE(right_speeds.has_value());
  result.left_speed = std::min((*left_speeds)[0], (*right_speeds)[0]);
  result.right_speed = std::max((*left_speeds)[1], (*right_speeds)[1]);
  result.left_jump =
      hlld::jump_vector(result.left_state, result.left_flux, result.left_speed);
  result.right_jump = hlld::jump_vector(result.right_state, result.right_flux,
                                        result.right_speed);
  for (size_t i = 0; i < srmhd::number_of_components; ++i) {
    result.scale =
        std::max({result.scale, std::abs(gsl::at(result.left_state, i)),
                  std::abs(gsl::at(result.right_state, i)),
                  std::abs(gsl::at(result.left_flux, i)),
                  std::abs(gsl::at(result.right_flux, i))});
  }
  return result;
}

// The eight unknowns that the paper (Mignone, Ugliano and Bodo, MNRAS 393,
// 1141, 2009) gives each region, its Eqs. (14) and (15): the state vector and
// the flux of a region follow from them without an equation of state. `field`
// holds the normal component first.
struct Region {
  double density;
  std::array<double, 3> velocity;
  std::array<double, 3> field;
  double total_enthalpy_density;
  double total_pressure;
};

void region_state_and_flux(const gsl::not_null<srmhd::StateVector*> state,
                           const gsl::not_null<srmhd::StateVector*> flux,
                           const Region& region) {
  const auto& v = region.velocity;
  const auto& b = region.field;
  const double lorentz_factor_squared =
      1.0 / (1.0 - square(v[0]) - square(v[1]) - square(v[2]));
  const double lorentz_factor = std::sqrt(lorentz_factor_squared);
  const double b_0 = lorentz_factor * (v[0] * b[0] + v[1] * b[1] + v[2] * b[2]);
  std::array<double, 3> b_comoving{};
  std::array<double, 3> momentum{};
  for (size_t k = 0; k < 3; ++k) {
    gsl::at(b_comoving, k) =
        gsl::at(b, k) / lorentz_factor + b_0 * gsl::at(v, k);
    gsl::at(momentum, k) =
        region.total_enthalpy_density * lorentz_factor_squared * gsl::at(v, k) -
        b_0 * gsl::at(b_comoving, k);
  }
  const double energy = region.total_enthalpy_density * lorentz_factor_squared -
                        region.total_pressure - square(b_0);
  *state = {{region.density, momentum[0], momentum[1], momentum[2],
             energy - region.density, b[1], b[2]}};
  (*flux)[srmhd::density_index] = region.density * v[0];
  for (size_t k = 0; k < 3; ++k) {
    gsl::at(*flux, srmhd::normal_momentum_index + k) =
        region.total_enthalpy_density * lorentz_factor_squared * gsl::at(v, k) *
            v[0] -
        gsl::at(b_comoving, k) * b_comoving[0];
  }
  (*flux)[srmhd::normal_momentum_index] += region.total_pressure;
  (*flux)[srmhd::energy_index] = momentum[0] - region.density * v[0];
  (*flux)[srmhd::first_transverse_field_index] = b[1] * v[0] - b[0] * v[1];
  (*flux)[srmhd::second_transverse_field_index] = b[2] * v[0] - b[0] * v[2];
}

// The fan of a face with the residual driven to round-off, or nothing if
// the kernel finds no admissible fan. `hlld::find_root` accepts a residual
// below 1e-12; a few more secant steps from its result give a root at which
// the jump conditions can be checked to round-off.
std::optional<hlld::Fan> converged_fan(const Setup& s, const Face& face) {
  const double b_n = face.normal_magnetic_field;
  const auto u_hll =
      srmhd::hll_state(s.left_state, s.left_flux, s.right_state, s.right_flux,
                       s.left_speed, s.right_speed);
  const auto f_hll = srmhd::hll_flux(s.left_state, s.left_flux, s.right_state,
                                     s.right_flux, s.left_speed, s.right_speed);
  bool from_quadratic = false;
  const auto seed = hlld::seed_pressure(
      make_not_null(&from_quadratic), u_hll, f_hll, b_n, s.left_total_pressure,
      s.right_total_pressure, face.adiabatic_index);
  if (not seed.has_value()) {
    return std::nullopt;
  }
  size_t evaluations = 0;
  const auto fan =
      hlld::find_root(make_not_null(&evaluations), s.left_jump, s.right_jump,
                      s.left_speed, s.right_speed, b_n, *seed);
  if (not fan.has_value()) {
    return std::nullopt;
  }
  // the iteration accepts only roots
  CHECK(std::abs(fan->residual) < hlld::root_residual_tolerance);
  const auto evaluate = [&s, &b_n](const double pressure) {
    return hlld::evaluate_fan(s.left_jump, s.right_jump, s.left_speed,
                              s.right_speed, b_n, pressure);
  };
  hlld::Fan previous = evaluate(fan->total_pressure * (1.0 + 1.0e-6));
  hlld::Fan current = *fan;
  for (size_t step = 0; step < 30 and std::abs(current.residual) > 1.0e-14 and
                        current.residual != previous.residual;
       ++step) {
    const double pressure =
        current.total_pressure -
        current.residual * (current.total_pressure - previous.total_pressure) /
            (current.residual - previous.residual);
    previous = current;
    current = evaluate(pressure);
  }
  // A residual that is not a number comes with a fan that is not admissible.
  if (not current.admissible or std::abs(current.residual) >= 1.0e-12 or
      not hlld::fast_wave_states_are_physical(current, s.left_jump,
                                              s.right_jump, s.left_speed,
                                              s.right_speed, b_n)) {
    return std::nullopt;
  }
  return current;
}

// The velocity between the rotational waves, Eq. (47) with the field of
// Eq. (45), on the side of `state`.
std::array<double, 3> velocity_at_contact(const hlld::FastWaveState& state,
                                          const std::array<double, 3>& field) {
  const auto& k = state.k;
  const double k_squared = square(k[0]) + square(k[1]) + square(k[2]);
  const double k_dot_field =
      k[0] * field[0] + k[1] * field[1] + k[2] * field[2];
  std::array<double, 3> result{};
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(result, i) = gsl::at(k, i) - gsl::at(field, i) * (1.0 - k_squared) /
                                             (state.eta - k_dot_field);
  }
  return result;
}

// The jump conditions lambda [U] = [F] across each of the five waves, with
// the state vector and the flux of every region built from its eight
// unknowns by the paper's Eqs. (14) and (15).
void test_jump_conditions(const gsl::not_null<std::mt19937*> generator) {
  const ScopedFpeState disable_fpes(false);
  size_t fans = 0;
  const size_t samples = 500;
  for (size_t sample = 0; sample < samples; ++sample) {
    const Face face = random_face(generator, sample % 2 == 0 ? 0.05 : 0.3);
    const Setup s = setup(face);
    const auto fan = converged_fan(s, face);
    if (not fan.has_value()) {
      continue;
    }
    ++fans;
    const double b_n = face.normal_magnetic_field;
    const double p = fan->total_pressure;
    const Approx local_approx = Approx::custom().epsilon(1.0e-9).scale(s.scale);
    const std::array<double, 3> contact_field{
        {b_n, fan->contact_field[1] / fan->rotational_speed_difference,
         fan->contact_field[2] / fan->rotational_speed_difference}};
    const auto left_velocity = velocity_at_contact(fan->left, contact_field);
    const auto right_velocity = velocity_at_contact(fan->right, contact_field);
    // at the root the two sides' velocities agree in all three components
    for (size_t i = 0; i < 3; ++i) {
      CHECK(gsl::at(left_velocity, i) ==
            local_approx(gsl::at(right_velocity, i)));
    }
    std::array<srmhd::StateVector, 2> contact_states{};
    std::array<srmhd::StateVector, 2> contact_fluxes{};
    for (const auto side : {hlld::Side::Left, hlld::Side::Right}) {
      const bool is_left = side == hlld::Side::Left;
      const hlld::FastWaveState& fast = is_left ? fan->left : fan->right;
      const hlld::JumpVector& jump = is_left ? s.left_jump : s.right_jump;
      const double speed = is_left ? s.left_speed : s.right_speed;
      const srmhd::StateVector& input_state =
          is_left ? s.left_state : s.right_state;
      const srmhd::StateVector& input_flux =
          is_left ? s.left_flux : s.right_flux;
      // behind the fast wave
      const auto fast_vector =
          hlld::fast_wave_state_vector(fast, jump, speed, b_n, p);
      const Region fast_region{fast_vector[srmhd::density_index],
                               fast.velocity,
                               {{b_n, fast.transverse_magnetic_field[0],
                                 fast.transverse_magnetic_field[1]}},
                               fast.total_enthalpy_density,
                               p};
      srmhd::StateVector fast_state{};
      srmhd::StateVector fast_flux{};
      region_state_and_flux(make_not_null(&fast_state),
                            make_not_null(&fast_flux), fast_region);
      // between the rotational wave and the contact wave
      const auto contact_vector =
          hlld::contact_state_vector(*fan, fast_vector, b_n, side);
      const Region contact_region{contact_vector[srmhd::density_index],
                                  is_left ? left_velocity : right_velocity,
                                  contact_field, fast.total_enthalpy_density,
                                  p};
      region_state_and_flux(
          make_not_null(&gsl::at(contact_states, is_left ? 0 : 1)),
          make_not_null(&gsl::at(contact_fluxes, is_left ? 0 : 1)),
          contact_region);
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        CAPTURE(i);
        // Eqs. (32) to (34) are the state vector of the region's unknowns
        CHECK(gsl::at(fast_vector, i) == local_approx(gsl::at(fast_state, i)));
        // the fast wave
        CHECK(speed * (gsl::at(fast_state, i) - gsl::at(input_state, i)) ==
              local_approx(gsl::at(fast_flux, i) - gsl::at(input_flux, i)));
        // Eqs. (50) to (52) likewise
        CHECK(
            gsl::at(contact_vector, i) ==
            local_approx(gsl::at(gsl::at(contact_states, is_left ? 0 : 1), i)));
        // the rotational wave, whose speed is the normal component of K
        CHECK(
            fast.k[0] * (gsl::at(contact_vector, i) - gsl::at(fast_state, i)) ==
            local_approx(gsl::at(gsl::at(contact_fluxes, is_left ? 0 : 1), i) -
                         gsl::at(fast_flux, i)));
      }
    }
    // the contact wave
    for (size_t i = 0; i < srmhd::number_of_components; ++i) {
      CHECK(fan->contact_speed * (gsl::at(contact_states[1], i) -
                                  gsl::at(contact_states[0], i)) ==
            local_approx(gsl::at(contact_fluxes[1], i) -
                         gsl::at(contact_fluxes[0], i)));
    }
  }
  // most of these faces have an admissible fan
  CHECK(fans > samples / 2);
}

// Identical states give the flux of that state on every ray, to the
// tolerance of the root.
void test_uniform_state(const gsl::not_null<std::mt19937*> generator) {
  const ScopedFpeState disable_fpes(false);
  for (size_t sample = 0; sample < 200; ++sample) {
    Face face = random_face(generator, 0.0);
    face.right = face.left;
    const Setup s = setup(face);
    const Approx local_approx =
        Approx::custom().epsilon(1.0e-10).scale(s.scale);
    for (const double ray_speed : {-0.999, -0.3, 0.0, 0.2, 0.999}) {
      srmhd::StateVector flux{};
      hlld::hlld_flux(make_not_null(&flux), face.left, face.right,
                      face.normal_magnetic_field, face.adiabatic_index,
                      ray_speed);
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        CHECK(gsl::at(flux, i) ==
              local_approx(gsl::at(s.left_flux, i) -
                           ray_speed * gsl::at(s.left_state, i)));
      }
    }
  }
}

// Identical states at rest with the field in the face, as the normal field
// vanishes: the flux is that of the state to round-off, whichever sign the
// normal field has, i.e. along either normal of the face. The rotational
// waves then lie within about |B^n| / sqrt(w) of the contact. With the
// offset of the difference of their speeds added in part of the fan only,
// the residual at the exact root is about
// -1e-12 (B^t)^2 / rho h for any B^n, the iteration stops off the root, and
// the flux of D reaches 1e-7 of the total pressure, with the sign of B^n.
// The seed of these faces, the root of the quadratic of the B^n -> 0 limit,
// is the total pressure minus (B^n)^2. The iteration accepts a root whose
// residual is below 1e-12, which leaves the flux off by up to a few 1e-12 of
// the total pressure; also where B^n is small, since round-off in the
// residual can turn down a seed that is the root to the last bit. The
// tolerances are about a hundred times the largest differences found on
// random states.
void test_uniform_state_with_field_in_face(
    const gsl::not_null<std::mt19937*> generator) {
  const ScopedFpeState disable_fpes(false);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  for (size_t sample = 0; sample < 20; ++sample) {
    const double adiabatic_index = sample % 2 == 0 ? 5.0 / 3.0 : 4.0 / 3.0;
    const double rho = std::pow(10.0, -1.0 + 2.0 * unit(*generator));
    const double pressure = rho * std::pow(10.0, -2.0 + 2.0 * unit(*generator));
    // a plasma beta between 1e-2 and 1; the rotor's ambient state has 0.02
    const double field = std::sqrt(
        2.0 * pressure / std::pow(10.0, -2.0 + 2.0 * unit(*generator)));
    const double angle = 2.0 * M_PI * unit(*generator);
    const auto state = ideal_gas_state(
        rho, pressure, {{0.0, 0.0, 0.0}},
        {{field * std::cos(angle), field * std::sin(angle)}}, adiabatic_index);
    for (const double magnitude :
         {0.0, 1.0e-14, 1.0e-13, 1.0e-12, 1.0e-11, 8.94e-11, 1.0e-10, 1.0e-9,
          1.0e-8, 1.0e-7, 1.0e-6, 1.0e-5}) {
      for (const double sign : {1.0, -1.0}) {
        const double b_n = sign * magnitude * std::sqrt(pressure);
        srmhd::StateVector state_vector{};
        srmhd::StateVector state_flux{};
        const double total_pressure =
            srmhd::state_and_flux(make_not_null(&state_vector),
                                  make_not_null(&state_flux), state, b_n);
        const Approx local_approx =
            Approx::custom()
                .epsilon(magnitude <= 1.0e-7 ? 1.6e-11 : 2.8e-10)
                .scale(total_pressure);
        const auto speeds = srmhd::fast_speed_bounds(state, b_n);
        REQUIRE(speeds.has_value());
        for (const double ray_speed : {0.0, 0.3, -0.6}) {
          CAPTURE(sample);
          CAPTURE(b_n);
          CAPTURE(ray_speed);
          srmhd::StateVector flux{};
          const auto result =
              hlld::hlld_flux(make_not_null(&flux), state, state, b_n,
                              adiabatic_index, ray_speed);
          // the fan, not the HLL flux, which is exact here too
          CHECK(result.outcome ==
                ((*speeds)[0] < ray_speed and ray_speed < (*speeds)[1]
                     ? hlld::Outcome::FanFromQuadraticSeed
                     : hlld::Outcome::Supersonic));
          for (size_t i = 0; i < srmhd::number_of_components; ++i) {
            CAPTURE(i);
            CHECK(gsl::at(flux, i) ==
                  local_approx(gsl::at(state_flux, i) -
                               ray_speed * gsl::at(state_vector, i)));
          }
        }
      }
    }
  }
}

// The isolated contact wave and the isolated rotational wave of Table 1 of
// the paper: on either side of the wave the flux is that of the input state
// there. The table gives the rotational wave to six digits.
void test_isolated_waves() {
  const ScopedFpeState disable_fpes(false);
  const double adiabatic_index = 5.0 / 3.0;
  const auto check = [&adiabatic_index](const Face& face,
                                        const double tolerance) {
    const Setup s = setup(face);
    // the speed of the wave, from the jump of the density
    const double wave_speed = (s.right_flux[srmhd::density_index] -
                               s.left_flux[srmhd::density_index]) /
                              (s.right_state[srmhd::density_index] -
                               s.left_state[srmhd::density_index]);
    const Approx local_approx =
        Approx::custom().epsilon(tolerance).scale(s.scale);
    for (const double offset : {-0.05, 0.05}) {
      const double ray_speed = wave_speed + offset;
      srmhd::StateVector flux{};
      const auto result = hlld::hlld_flux(
          make_not_null(&flux), face.left, face.right,
          face.normal_magnetic_field, adiabatic_index, ray_speed);
      CHECK(result.outcome == hlld::Outcome::FiveWave);
      // a single wave: the fan is a root to round-off
      CHECK(std::abs(result.residual) < 1.0e-9);
      const auto& state = offset < 0.0 ? s.left_state : s.right_state;
      const auto& input_flux = offset < 0.0 ? s.left_flux : s.right_flux;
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
    // it is the left-going Alfven wave of either state, and it stands still
    const Approx table_digits = Approx::custom().epsilon(1.0e-4).scale(1.0);
    CHECK(wave_speed == table_digits(0.0));
    CHECK(left_going_alfven_speed(face.left, 2.4) == table_digits(0.0));
    CHECK(left_going_alfven_speed(face.right, 2.4) == table_digits(0.0));
  }
}

// Without a normal field the fan has three waves and the pressure is the
// root of the quadratic, Eq. (55): the flux is then that of the HLLC solver
// with the total pressure, written out here. With a transverse field, the
// faces where the kernel finds no fan are skipped. Without any field, on
// faces with jumps of 0.1, the kernel takes the fan on every face, and its
// flux is the hydrodynamic HLLC flux to round-off.
void test_vanishing_normal_field(const gsl::not_null<std::mt19937*> generator,
                                 const bool zero_transverse_field) {
  const ScopedFpeState disable_fpes(false);
  CAPTURE(zero_transverse_field);
  // about a hundred times the largest differences found on random faces
  const double tolerance = zero_transverse_field ? 3.2e-13 : 3.1e-13;
  size_t fans = 0;
  for (size_t sample = 0; sample < 200; ++sample) {
    Face face = random_face(generator, zero_transverse_field ? 0.1 : 0.2);
    face.normal_magnetic_field = 0.0;
    if (zero_transverse_field) {
      face.left.transverse_magnetic_field = {{0.0, 0.0}};
      face.right.transverse_magnetic_field = {{0.0, 0.0}};
    }
    const Setup s = setup(face);
    const auto u_hll =
        srmhd::hll_state(s.left_state, s.left_flux, s.right_state, s.right_flux,
                         s.left_speed, s.right_speed);
    const auto f_hll =
        srmhd::hll_flux(s.left_state, s.left_flux, s.right_state, s.right_flux,
                        s.left_speed, s.right_speed);
    const double energy =
        u_hll[srmhd::energy_index] + u_hll[srmhd::density_index];
    const double energy_flux =
        f_hll[srmhd::energy_index] + f_hll[srmhd::density_index];
    const double momentum_flux = f_hll[srmhd::normal_momentum_index];
    const double linear = energy - momentum_flux;
    const double constant = u_hll[srmhd::normal_momentum_index] * energy_flux -
                            momentum_flux * energy;
    const double pressure =
        0.5 * (-linear + std::sqrt(square(linear) - 4.0 * constant));
    // the root of F_E lambda^2 - (E + F_S) lambda + S = 0 inside the light
    // cone, written so that it does not cancel
    const double momentum = u_hll[srmhd::normal_momentum_index];
    const double sum = energy + momentum_flux;
    const double contact_speed =
        2.0 * momentum /
        (sum + std::sqrt(square(sum) - 4.0 * energy_flux * momentum));
    // the state between a fast wave and the contact wave
    const auto star_flux = [&pressure, &contact_speed](
                               const srmhd::StateVector& u,
                               const srmhd::StateVector& f, const double speed,
                               const double total_pressure,
                               const double normal_velocity,
                               const double ray_speed) {
      const double factor = (speed - normal_velocity) / (speed - contact_speed);
      const double input_energy =
          u[srmhd::energy_index] + u[srmhd::density_index];
      const double star_energy =
          (input_energy * (speed - normal_velocity) + pressure * contact_speed -
           total_pressure * normal_velocity) /
          (speed - contact_speed);
      srmhd::StateVector star = u;
      for (auto& component : star) {
        component *= factor;
      }
      star[srmhd::normal_momentum_index] =
          (star_energy + pressure) * contact_speed;
      star[srmhd::energy_index] = star_energy - star[srmhd::density_index];
      srmhd::StateVector result{};
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        gsl::at(result, i) = gsl::at(f, i) +
                             speed * (gsl::at(star, i) - gsl::at(u, i)) -
                             ray_speed * gsl::at(star, i);
      }
      return result;
    };
    const Approx local_approx =
        Approx::custom().epsilon(tolerance).scale(s.scale);
    for (const double offset : {-0.01, 0.01}) {
      const double ray_speed = contact_speed + offset;
      if (ray_speed <= s.left_speed or ray_speed >= s.right_speed) {
        continue;
      }
      srmhd::StateVector flux{};
      const auto result =
          hlld::hlld_flux(make_not_null(&flux), face.left, face.right, 0.0,
                          face.adiabatic_index, ray_speed);
      if (result.outcome == hlld::Outcome::Hll and not zero_transverse_field) {
        continue;
      }
      ++fans;
      CHECK(result.outcome == hlld::Outcome::FanFromQuadraticSeed);
      const auto expected =
          offset < 0.0 ? star_flux(s.left_state, s.left_flux, s.left_speed,
                                   s.left_total_pressure, face.left.velocity[0],
                                   ray_speed)
                       : star_flux(s.right_state, s.right_flux, s.right_speed,
                                   s.right_total_pressure,
                                   face.right.velocity[0], ray_speed);
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        CAPTURE(i);
        CHECK(gsl::at(flux, i) == local_approx(gsl::at(expected, i)));
      }
    }
  }
  if (zero_transverse_field) {
    // the fan on both rays of every face
    CHECK(fans == 400);
  } else {
    CHECK(fans > 200);
  }
}

// The flux as a function of the speed of the ray: beyond the fan it is the
// flux of the upwind state exactly; inside a region it is linear with the
// slope minus the state of the region; across a wave it is continuous.
void test_ray_dependence(const gsl::not_null<std::mt19937*> generator) {
  const ScopedFpeState disable_fpes(false);
  size_t fans = 0;
  for (size_t sample = 0; sample < 200; ++sample) {
    const Face face = random_face(generator, 0.2);
    const Setup s = setup(face);
    const double b_n = face.normal_magnetic_field;
    const auto flux_at = [&face, &b_n](const double ray_speed) {
      srmhd::StateVector flux{};
      hlld::hlld_flux(make_not_null(&flux), face.left, face.right, b_n,
                      face.adiabatic_index, ray_speed);
      return flux;
    };
    // Beyond the fan, and exactly on its edges: the flux of the input
    // state, to the rounding of one multiplication and one subtraction (a
    // compiler may fuse them here and not in the solver, or the reverse).
    const Approx upwind_approx =
        Approx::custom().epsilon(1.0e-14).scale(s.scale);
    for (const double ray_speed :
         {s.left_speed, 0.5 * (s.left_speed - 1.0), -1.0, -1.5}) {
      const auto flux = flux_at(ray_speed);
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        CHECK(gsl::at(flux, i) ==
              upwind_approx(gsl::at(s.left_flux, i) -
                            ray_speed * gsl::at(s.left_state, i)));
      }
    }
    for (const double ray_speed :
         {s.right_speed, 0.5 * (s.right_speed + 1.0), 1.0, 1.5}) {
      const auto flux = flux_at(ray_speed);
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        CHECK(gsl::at(flux, i) ==
              upwind_approx(gsl::at(s.right_flux, i) -
                            ray_speed * gsl::at(s.right_state, i)));
      }
    }
    // The fan of this face, as hlld_flux finds it. The same fan serves
    // every ray: only the sampling depends on the ray.
    const auto u_hll =
        srmhd::hll_state(s.left_state, s.left_flux, s.right_state, s.right_flux,
                         s.left_speed, s.right_speed);
    const auto f_hll =
        srmhd::hll_flux(s.left_state, s.left_flux, s.right_state, s.right_flux,
                        s.left_speed, s.right_speed);
    bool from_quadratic = false;
    const auto seed = hlld::seed_pressure(
        make_not_null(&from_quadratic), u_hll, f_hll, b_n,
        s.left_total_pressure, s.right_total_pressure, face.adiabatic_index);
    if (not seed.has_value()) {
      continue;
    }
    size_t evaluations = 0;
    const auto fan =
        hlld::find_root(make_not_null(&evaluations), s.left_jump, s.right_jump,
                        s.left_speed, s.right_speed, b_n, *seed);
    if (not(fan.has_value() and hlld::fast_wave_states_are_physical(
                                    *fan, s.left_jump, s.right_jump,
                                    s.left_speed, s.right_speed, b_n))) {
      continue;
    }
    ++fans;
    const std::array<double, 5> waves{{s.left_speed, fan->left.k[0],
                                       fan->contact_speed, fan->right.k[0],
                                       s.right_speed}};
    const std::array<srmhd::StateVector, 2> fast_vectors{
        {hlld::fast_wave_state_vector(fan->left, s.left_jump, s.left_speed, b_n,
                                      fan->total_pressure),
         hlld::fast_wave_state_vector(fan->right, s.right_jump, s.right_speed,
                                      b_n, fan->total_pressure)}};
    const std::array<srmhd::StateVector, 4> regions{
        {fast_vectors[0],
         hlld::contact_state_vector(*fan, fast_vectors[0], b_n,
                                    hlld::Side::Left),
         hlld::contact_state_vector(*fan, fast_vectors[1], b_n,
                                    hlld::Side::Right),
         fast_vectors[1]}};
    const Approx local_approx = Approx::custom().epsilon(1.0e-9).scale(s.scale);
    // The region tests have a slack of 1e-6 in the speed, and the contact
    // wave carries the residual of the root: continuity holds to those.
    const Approx across_a_wave =
        Approx::custom().epsilon(1.0e-4).scale(s.scale);
    for (size_t region = 0; region < 4; ++region) {
      const double width = gsl::at(waves, region + 1) - gsl::at(waves, region);
      if (width < 1.0e-3) {
        continue;
      }
      const double first = gsl::at(waves, region) + 0.25 * width;
      const double second = gsl::at(waves, region) + 0.75 * width;
      const auto flux_first = flux_at(first);
      const auto flux_second = flux_at(second);
      const auto flux_middle = flux_at(0.5 * (first + second));
      const auto flux_low = flux_at(gsl::at(waves, region) + 1.0e-5);
      const auto flux_below = flux_at(gsl::at(waves, region) - 1.0e-5);
      for (size_t i = 0; i < srmhd::number_of_components; ++i) {
        CAPTURE(region);
        CAPTURE(i);
        CHECK(gsl::at(flux_second, i) - gsl::at(flux_first, i) ==
              local_approx(-(second - first) *
                           gsl::at(gsl::at(regions, region), i)));
        CHECK(gsl::at(flux_middle, i) ==
              local_approx(0.5 *
                           (gsl::at(flux_first, i) + gsl::at(flux_second, i))));
        CHECK(gsl::at(flux_low, i) == across_a_wave(gsl::at(flux_below, i)));
      }
    }
  }
  CHECK(fans > 100);
}

// Faces without an admissible fan take the flux of the HLL fan, on the ray.
void test_fallback() {
  const ScopedFpeState disable_fpes(false);
  const double adiabatic_index = 5.0 / 3.0;
  // The field along the normal and faster than sound, at rest. With the fast
  // speeds themselves as the outer speeds, each rotational wave coincides
  // with its fast wave, and no trial pressure but the exact one passes the
  // tests on the order of the waves. The bounds of the fast speeds, the
  // solver's own outer speeds, keep the waves apart, and the fan is found.
  const Face face{ideal_gas_state(1.0, 0.1, {{0.0, 0.0, 0.0}}, {{0.0, 0.0}},
                                  adiabatic_index),
                  ideal_gas_state(0.5, 0.05, {{0.0, 0.0, 0.0}}, {{0.0, 0.0}},
                                  adiabatic_index),
                  2.0, adiabatic_index};
  const Setup s = setup(face);
  const auto left_speeds =
      srmhd::magnetosonic_speeds(face.left, face.normal_magnetic_field);
  const auto right_speeds =
      srmhd::magnetosonic_speeds(face.right, face.normal_magnetic_field);
  REQUIRE(left_speeds.has_value());
  REQUIRE(right_speeds.has_value());
  const std::array<double, 2> fast_speeds{
      {std::min((*left_speeds)[0], (*right_speeds)[0]),
       std::max((*left_speeds)[3], (*right_speeds)[3])}};
  const auto u_hll =
      srmhd::hll_state(s.left_state, s.left_flux, s.right_state, s.right_flux,
                       fast_speeds[0], fast_speeds[1]);
  const auto f_hll =
      srmhd::hll_flux(s.left_state, s.left_flux, s.right_state, s.right_flux,
                      fast_speeds[0], fast_speeds[1]);
  for (const double ray_speed : {0.0, 0.3, -0.6}) {
    CAPTURE(ray_speed);
    srmhd::StateVector flux{};
    const auto result = hlld::hlld_flux(
        make_not_null(&flux), face.left, face.right, face.normal_magnetic_field,
        adiabatic_index, ray_speed, fast_speeds);
    CHECK(result.outcome == hlld::Outcome::Hll);
    CHECK(result.evaluations > 0);
    CHECK(result.residual == 0.0);
    const Approx hll_approx = Approx::custom().epsilon(1.0e-14).scale(s.scale);
    for (size_t i = 0; i < srmhd::number_of_components; ++i) {
      CHECK(gsl::at(flux, i) ==
            hll_approx(gsl::at(f_hll, i) - ray_speed * gsl::at(u_hll, i)));
    }
    const auto with_bounds =
        hlld::hlld_flux(make_not_null(&flux), face.left, face.right,
                        face.normal_magnetic_field, adiabatic_index, ray_speed);
    CHECK(with_bounds.outcome == hlld::Outcome::FiveWave);
    CHECK(std::abs(with_bounds.residual) < hlld::root_residual_tolerance);
  }
  // a trial pressure far from the root is not admissible
  CHECK_FALSE(hlld::evaluate_fan(s.left_jump, s.right_jump, s.left_speed,
                                 s.right_speed, face.normal_magnetic_field,
                                 100.0 * s.left_total_pressure)
                  .admissible);
  // a state without speeds gives the face the light cone, and with it the
  // HLL flux between -1 and 1 where no fan is found
  Face superluminal = face;
  superluminal.right.velocity = {{0.9, 0.9, 0.0}};
  srmhd::StateVector flux{};
  CHECK(hlld::hlld_flux(make_not_null(&flux), superluminal.left,
                        superluminal.right, 2.0, adiabatic_index, 0.0)
            .outcome == hlld::Outcome::Hll);
  for (const double ray_speed : {-1.0, 1.0}) {
    CHECK(hlld::hlld_flux(make_not_null(&flux), superluminal.left,
                          superluminal.right, 2.0, adiabatic_index, ray_speed)
              .outcome == hlld::Outcome::Supersonic);
  }
}

// The seed: which of the two it is, and what it is for identical states.
void test_seed() {
  const double adiabatic_index = 4.0 / 3.0;
  const auto state = ideal_gas_state(1.2, 0.4, {{0.2, -0.1, 0.3}},
                                     {{0.3, -0.2}}, adiabatic_index);
  for (const double threshold_factor : {0.9, 1.1}) {
    // (B^n)^2 / p_T just below and just above the threshold; p_T depends
    // on B^n, so iterate to the value that gives the ratio
    double b_n = 0.05;
    srmhd::StateVector u{};
    srmhd::StateVector f{};
    double total_pressure = 0.0;
    for (size_t iteration = 0; iteration < 50; ++iteration) {
      total_pressure = srmhd::state_and_flux(make_not_null(&u),
                                             make_not_null(&f), state, b_n);
      b_n = std::sqrt(threshold_factor * hlld::quadratic_seed_threshold *
                      total_pressure);
    }
    total_pressure =
        srmhd::state_and_flux(make_not_null(&u), make_not_null(&f), state, b_n);
    bool from_quadratic = false;
    // the HLL fan of two identical states is that state
    const auto seed =
        hlld::seed_pressure(make_not_null(&from_quadratic), u, f, b_n,
                            total_pressure, total_pressure, adiabatic_index);
    REQUIRE(seed.has_value());
    CHECK(from_quadratic == (threshold_factor < 1.0));
    if (not from_quadratic) {
      const Approx local_approx = Approx::custom().epsilon(1.0e-12).scale(1.0);
      CHECK(*seed == local_approx(total_pressure));
    }
  }
  {
    // without a normal field the quadratic gives the total pressure of a
    // uniform state exactly
    srmhd::StateVector u{};
    srmhd::StateVector f{};
    const double total_pressure =
        srmhd::state_and_flux(make_not_null(&u), make_not_null(&f), state, 0.0);
    bool from_quadratic = false;
    const auto seed =
        hlld::seed_pressure(make_not_null(&from_quadratic), u, f, 0.0,
                            total_pressure, total_pressure, adiabatic_index);
    REQUIRE(seed.has_value());
    CHECK(from_quadratic);
    const Approx local_approx = Approx::custom().epsilon(1.0e-12).scale(1.0);
    CHECK(*seed == local_approx(total_pressure));
  }
}

// The tests against an independent reference,
// SpecialRelativisticMhdReference.py, called through KernelReference.py: the
// five-wave fan of the paper derived from its equations without any solver's
// code. The reference finds no root. It evaluates the fan at a given total
// pressure, here the kernel's root or a trial pressure near it, with the
// kernel's outer speeds, so that round-off is the only difference between the
// two.

// The tolerances, about a hundred times the largest differences found on 1e5
// random faces of each family: of the states behind the fast waves, the
// rotational speeds and the field between them; of the contact velocities,
// the residual and the contact speed; of the flux on a ray; of the seed. At a
// low plasma beta, where the outer speeds can lie within 1e-4 of the speed of
// light, the states behind the fast waves follow from small differences of
// large numbers, and the two codes agree to fewer digits there; so does the
// gas pressure of the HLL state, small against the field's. The root of the
// quadratic loses digits where it cancels.
struct Tolerances {
  double fast_wave;
  double contact;
  double ray_flux;
  double seed;
};
constexpr Tolerances ordinary_tolerances{1.0e-12, 5.0e-12, 4.0e-11, 3.0e-10};
constexpr Tolerances low_beta_tolerances{7.0e-10, 1.1e-8, 2.0e-11, 1.7e-9};

// The families of random faces: `random_face` at the jumps 0.05 and 0.3, with
// a field 30 times stronger (a low plasma beta), and with 0.03 times the
// normal field drawn (so that the seed is the root of the quadratic); and the
// fewest faces of a family on which the kernel must accept a fan.
struct Family {
  const char* name;
  double jump;
  double field_factor;
  double normal_field_factor;
  Tolerances tolerances;
  size_t fewest_fans;
};
constexpr size_t faces_per_family = 50;
constexpr std::array<Family, 4> families{
    {{"jump 0.05", 0.05, 1.0, 1.0, ordinary_tolerances, 45},
     {"jump 0.3", 0.3, 1.0, 1.0, ordinary_tolerances, 40},
     {"low beta", 0.3, 30.0, 1.0, low_beta_tolerances, 4},
     {"small normal field", 0.3, 1.0, 0.03, ordinary_tolerances, 40}}};

// The tolerances of the outer speeds and of the HLL state and flux, about a
// hundred times the largest differences found on random faces.
constexpr double outer_speed_tolerance = 3.4e-14;
constexpr double hll_tolerance = 2.0e-13;

// The trial pressures besides the root, as multiples of the root.
constexpr std::array<double, 2> trial_pressure_factors{{0.97, 1.03}};

// The fan the kernel accepts at a face, found as `hlld::hlld_flux` finds it,
// or nothing where `hlld_flux` takes the HLL flux. `from_quadratic` is set
// where the seed is the root of the quadratic.
std::optional<hlld::Fan> kernel_root(const gsl::not_null<bool*> from_quadratic,
                                     const Setup& s, const Face& face) {
  const double b_n = face.normal_magnetic_field;
  const auto u_hll =
      srmhd::hll_state(s.left_state, s.left_flux, s.right_state, s.right_flux,
                       s.left_speed, s.right_speed);
  const auto f_hll = srmhd::hll_flux(s.left_state, s.left_flux, s.right_state,
                                     s.right_flux, s.left_speed, s.right_speed);
  const auto seed = hlld::seed_pressure(
      from_quadratic, u_hll, f_hll, b_n, s.left_total_pressure,
      s.right_total_pressure, face.adiabatic_index);
  if (not seed.has_value()) {
    return std::nullopt;
  }
  size_t evaluations = 0;
  auto fan =
      hlld::find_root(make_not_null(&evaluations), s.left_jump, s.right_jump,
                      s.left_speed, s.right_speed, b_n, *seed);
  if (not(fan.has_value() and hlld::fast_wave_states_are_physical(
                                  *fan, s.left_jump, s.right_jump, s.left_speed,
                                  s.right_speed, b_n))) {
    return std::nullopt;
  }
  return fan;
}

// The reference's fan at a total pressure, the first numbers that
// KernelReference.hlld_fan returns; the fluxes on the rays follow them.
constexpr size_t reference_fan_size = 46;

struct ReferenceSide {
  std::array<double, 3> velocity;
  std::array<double, 2> transverse_magnetic_field;
  double total_enthalpy_density;
  double eta;
  std::array<double, 3> k;
};

struct ReferenceFan {
  bool failed;
  bool degenerate;
  bool admissible;
  // each condition 1 or 0, or NaN where the reference leaves it out
  std::array<double, 12> admissibility;
  std::array<double, 4> order;
  std::array<ReferenceSide, 2> sides;
  double rotational_speed_difference;
  std::array<double, 2> contact_field;
  std::array<double, 2> contact_normal_velocity;
  double residual;
  double contact_speed;
};

// The reference's fan at the total pressure `total_pressure` and its flux on
// each of `rays`.
std::vector<double> call_reference(const Face& face, const Setup& s,
                                   const double total_pressure,
                                   const std::vector<double>& rays) {
  auto values = pypp::call<std::vector<double>>(
      "KernelReference", "hlld_fan", reference_state(face.left),
      reference_state(face.right), face.normal_magnetic_field, s.left_speed,
      s.right_speed, total_pressure, rays);
  REQUIRE(values.size() ==
          reference_fan_size + srmhd::number_of_components * rays.size());
  return values;
}

ReferenceFan reference_fan(const std::vector<double>& values) {
  ReferenceFan result{};
  result.failed = values[0] != 0.0;
  if (result.failed) {
    return result;
  }
  result.degenerate = values[1] != 0.0;
  result.admissible = values[2] != 0.0;
  size_t next = 3;
  const auto take = [&values, &next](auto& destination) {
    for (auto& component : destination) {
      component = values[next];
      ++next;
    }
  };
  take(result.admissibility);
  take(result.order);
  for (auto& side : result.sides) {
    take(side.velocity);
    take(side.transverse_magnetic_field);
    side.total_enthalpy_density = values[next];
    side.eta = values[next + 1];
    next += 2;
    take(side.k);
  }
  result.rotational_speed_difference = values[next];
  ++next;
  take(result.contact_field);
  take(result.contact_normal_velocity);
  result.residual = values[next];
  result.contact_speed = values[next + 1];
  return result;
}

// The kernel's fan at a trial pressure against the reference's, quantity by
// quantity: velocities and speeds absolutely, fields relative to the square
// root of the face's scale, the total enthalpy densities relative to it.
void check_fan(const hlld::Fan& fan, const ReferenceFan& expected,
               const double scale, const Tolerances& tolerances) {
  const Approx speed_approx =
      Approx::custom().epsilon(tolerances.fast_wave).scale(1.0);
  const Approx field_approx =
      Approx::custom().epsilon(tolerances.fast_wave).scale(std::sqrt(scale));
  const Approx enthalpy_approx =
      Approx::custom().epsilon(tolerances.fast_wave).scale(scale);
  CAPTURE(fan.rotational_speed_difference);
  for (size_t side = 0; side < 2; ++side) {
    CAPTURE(side);
    const hlld::FastWaveState& state = side == 0 ? fan.left : fan.right;
    const ReferenceSide& reference = gsl::at(expected.sides, side);
    for (size_t i = 0; i < 3; ++i) {
      CHECK(gsl::at(state.velocity, i) ==
            speed_approx(gsl::at(reference.velocity, i)));
      CHECK(gsl::at(state.k, i) == speed_approx(gsl::at(reference.k, i)));
    }
    for (size_t i = 0; i < 2; ++i) {
      CHECK(gsl::at(state.transverse_magnetic_field, i) ==
            field_approx(gsl::at(reference.transverse_magnetic_field, i)));
    }
    CHECK(state.total_enthalpy_density ==
          enthalpy_approx(reference.total_enthalpy_density));
    CHECK(state.eta == field_approx(reference.eta));
  }
  CHECK(fan.rotational_speed_difference ==
        speed_approx(expected.rotational_speed_difference));
  for (size_t t = 0; t < 2; ++t) {
    CHECK(gsl::at(fan.contact_field, t + 1) ==
          field_approx(gsl::at(expected.contact_field, t)));
  }
  const Approx contact_approx =
      Approx::custom().epsilon(tolerances.contact).scale(1.0);
  for (size_t side = 0; side < 2; ++side) {
    CHECK(gsl::at(fan.contact_normal_velocity, side) ==
          contact_approx(gsl::at(expected.contact_normal_velocity, side)));
  }
  CHECK(fan.residual == contact_approx(expected.residual));
  CHECK(fan.contact_speed == contact_approx(expected.contact_speed));
}

// The first steps of the solve from the two states against the reference's:
// the outer speeds; the HLL state and flux at the kernel's outer speeds; the
// total pressure of the ideal gas with the HLL state, which the kernel finds
// where the reference finds any, and which is one of the reference's; and,
// where the kernel's seed is the root of the quadratic, that root. Returns
// whether it compared such a root.
bool check_first_steps(const Face& face, const Setup& s,
                       const double seed_tolerance) {
  const double b_n = face.normal_magnetic_field;
  const auto expected = pypp::call<std::vector<double>>(
      "KernelReference", "hlld_first_steps", reference_state(face.left),
      reference_state(face.right), b_n, s.left_speed, s.right_speed,
      face.adiabatic_index);
  // the outer speeds, the HLL state and flux and the root of the quadratic,
  // then the total pressures of the ideal gases
  const size_t gases_offset = 3 + 2 * srmhd::number_of_components;
  REQUIRE(expected.size() >= gases_offset);
  const Approx speed_approx =
      Approx::custom().epsilon(outer_speed_tolerance).scale(1.0);
  CHECK(s.left_speed == speed_approx(expected[0]));
  CHECK(s.right_speed == speed_approx(expected[1]));
  const auto u_hll =
      srmhd::hll_state(s.left_state, s.left_flux, s.right_state, s.right_flux,
                       s.left_speed, s.right_speed);
  const auto f_hll = srmhd::hll_flux(s.left_state, s.left_flux, s.right_state,
                                     s.right_flux, s.left_speed, s.right_speed);
  const Approx hll_approx =
      Approx::custom().epsilon(hll_tolerance).scale(s.scale);
  for (size_t i = 0; i < srmhd::number_of_components; ++i) {
    CAPTURE(i);
    CHECK(gsl::at(u_hll, i) == hll_approx(expected[2 + i]));
    CHECK(gsl::at(f_hll, i) ==
          hll_approx(expected[2 + srmhd::number_of_components + i]));
  }
  const Approx seed_approx =
      Approx::custom().epsilon(seed_tolerance).scale(0.0);
  const auto total_pressure =
      srmhd::ideal_gas_total_pressure(u_hll, b_n, face.adiabatic_index);
  CHECK(total_pressure.has_value() == (expected.size() > gases_offset));
  if (total_pressure.has_value() and expected.size() > gases_offset) {
    double nearest = expected[gases_offset];
    for (size_t i = gases_offset + 1; i < expected.size(); ++i) {
      if (std::abs(expected[i] - *total_pressure) <
          std::abs(nearest - *total_pressure)) {
        nearest = expected[i];
      }
    }
    CHECK(*total_pressure == seed_approx(nearest));
  }
  bool from_quadratic = false;
  const auto seed = hlld::seed_pressure(
      make_not_null(&from_quadratic), u_hll, f_hll, b_n, s.left_total_pressure,
      s.right_total_pressure, face.adiabatic_index);
  if (not from_quadratic) {
    return false;
  }
  // The root of the quadratic passes through zero where m F_E = F_m E, and
  // the two terms of that constant cancel there (by five digits on the faces
  // whose relative difference came closest to the tolerance). It is a
  // starting point of the root search, so it is compared to the face's
  // pressure scale, the larger of the two total pressures, and not relatively.
  const Approx root_approx =
      Approx::custom()
          .epsilon(seed_tolerance)
          .scale(std::max(s.left_total_pressure, s.right_total_pressure));
  const double root = expected[gases_offset - 1];
  CHECK(seed.has_value() == not std::isnan(root));
  if (seed.has_value()) {
    CHECK(*seed == root_approx(root));
  }
  return true;
}

// What the assertions on a family count.
struct FamilyCounts {
  // the faces where the kernel accepts a fan
  size_t fans = 0;
  // the faces whose seed is the root of the quadratic
  size_t quadratic_seeds = 0;
  // the fans compared, at the roots and at the trial pressures
  size_t trial_pressures = 0;
  // the rays compared
  size_t rays = 0;
  // the trial pressures where only one of the two codes has a fan
  size_t failure_mismatch = 0;
  // the roots the reference does not accept, or where its waves are out of
  // order
  size_t not_admissible = 0;
  size_t not_ordered = 0;
};

// The kernel's fan at its root or at a trial pressure against the
// reference's. Off the root, a fan the reference does not accept or whose
// waves are out of order is not compared: its contact velocity can lie next
// to a pole of Eq. (47), where eta - K.B vanishes and round-off is unbounded.
void check_trial_pressure(const gsl::not_null<FamilyCounts*> counts,
                          const hlld::Fan& fan, const ReferenceFan& expected,
                          const bool is_root, const double scale,
                          const Tolerances& tolerances) {
  if (expected.failed != std::isnan(fan.residual)) {
    ++counts->failure_mismatch;
  }
  if (expected.failed or expected.degenerate) {
    return;
  }
  if (not is_root and
      not(expected.admissible and
          std::all_of(expected.order.begin(), expected.order.end(),
                      [](const double flag) { return flag == 1.0; }))) {
    return;
  }
  ++counts->trial_pressures;
  check_fan(fan, expected, scale, tolerances);
  if (is_root) {
    if (not expected.admissible) {
      ++counts->not_admissible;
    }
    if (std::any_of(expected.order.begin(), expected.order.end(),
                    [](const double flag) { return flag == 0.0; })) {
      ++counts->not_ordered;
    }
  }
}

// The kernel's flux at its root on each ray against the reference's, which
// follows the reference's fan in `values`. On every ray `hlld_flux` takes the
// same root.
void check_ray_fluxes(const gsl::not_null<FamilyCounts*> counts,
                      const Face& face, const hlld::Fan& root,
                      const bool from_quadratic,
                      const std::vector<double>& rays,
                      const std::vector<double>& values, const double scale,
                      const double tolerance) {
  const Approx flux_approx = Approx::custom().epsilon(tolerance).scale(scale);
  for (size_t ray = 0; ray < rays.size(); ++ray) {
    const double ray_speed = rays[ray];
    CAPTURE(ray_speed);
    srmhd::StateVector flux{};
    const auto result = hlld::hlld_flux(make_not_null(&flux), face.left,
                                        face.right, face.normal_magnetic_field,
                                        face.adiabatic_index, ray_speed);
    CHECK(result.outcome == (from_quadratic
                                 ? hlld::Outcome::FanFromQuadraticSeed
                                 : hlld::Outcome::FiveWave));
    CHECK(result.residual == root.residual);
    ++counts->rays;
    const size_t offset =
        reference_fan_size + srmhd::number_of_components * ray;
    for (size_t i = 0; i < srmhd::number_of_components; ++i) {
      CAPTURE(i);
      CHECK(gsl::at(flux, i) == flux_approx(values[offset + i]));
    }
  }
}

// On the faces of a family: the kernel's fan at its root and at the trial
// pressures against the reference's, and its flux at the root on a ray in
// each of the four inner regions against the reference's flux on that ray.
// A spurious root is not compared.
void test_reference_family(const gsl::not_null<std::mt19937*> generator,
                           const Family& family) {
  INFO("family " << family.name);
  FamilyCounts counts{};
  for (size_t sample = 0; sample < faces_per_family; ++sample) {
    Face face = random_face(generator, family.jump, family.field_factor);
    face.normal_magnetic_field *= family.normal_field_factor;
    const double b_n = face.normal_magnetic_field;
    const Setup s = setup(face);
    {
      INFO("face " << describe(face));
      if (check_first_steps(face, s, family.tolerances.seed)) {
        ++counts.quadratic_seeds;
      }
    }
    bool from_quadratic = false;
    const auto root = kernel_root(make_not_null(&from_quadratic), s, face);
    if (not root.has_value()) {
      continue;
    }
    ++counts.fans;
    if (not is_genuine_root(root->rotational_speed_difference, b_n)) {
      continue;
    }
    INFO("face " << describe(face));
    const std::vector<double> rays = midpoint_rays(std::array<double, 5>{
        {s.left_speed, root->left.k[0], root->contact_speed, root->right.k[0],
         s.right_speed}});
    const auto at_root = call_reference(face, s, root->total_pressure, rays);
    {
      const double pressure = root->total_pressure;
      CAPTURE(pressure);
      check_trial_pressure(make_not_null(&counts), *root,
                           reference_fan(at_root), true, s.scale,
                           family.tolerances);
    }
    for (const double factor : trial_pressure_factors) {
      const double pressure = factor * root->total_pressure;
      CAPTURE(pressure);
      check_trial_pressure(
          make_not_null(&counts),
          hlld::evaluate_fan(s.left_jump, s.right_jump, s.left_speed,
                             s.right_speed, b_n, pressure),
          reference_fan(call_reference(face, s, pressure, {})), false, s.scale,
          family.tolerances);
    }
    check_ray_fluxes(make_not_null(&counts), face, *root, from_quadratic, rays,
                     at_root, s.scale, family.tolerances.ray_flux);
  }
  CHECK(counts.fans >= family.fewest_fans);
  // Where the normal field is small, every seed is the root of the quadratic,
  // and every one is compared.
  if (family.normal_field_factor < 1.0) {
    CHECK(counts.quadratic_seeds == faces_per_family);
  }
  CHECK(counts.trial_pressures > counts.fans);
  CHECK(counts.rays > counts.fans);
  // The two codes agree where the fan has no enthalpy behind a fast wave, and
  // the reference accepts every root the kernel accepts, its waves in order.
  CHECK(counts.failure_mismatch == 0);
  CHECK(counts.not_admissible == 0);
  CHECK(counts.not_ordered == 0);
}

// The four shock tubes of Table 1 of the paper, against values from a
// 30-digit evaluation of the paper's equations in Mathematica, rounded to
// doubles: the outer speeds, the root, the three inner wave speeds and the
// flux on the ray w = 0. The root is the only admissible one on each face,
// at least 13 per cent from any other. The ray of the third lies on the
// contact, by symmetry; the flux is continuous there.
void test_shock_tubes() {
  struct ShockTube {
    double adiabatic_index;
    double normal_magnetic_field;
    std::array<double, 2> rho;
    std::array<double, 2> pressure;
    std::array<std::array<double, 3>, 2> velocity;
    std::array<std::array<double, 2>, 2> field;
    std::array<double, 2> outer_speeds;
    double root;
    std::array<double, 3> wave_speeds;
    srmhd::StateVector flux;
  };
  const std::array<ShockTube, 4> shock_tubes{
      {{2.0,
        0.5,
        {{1.0, 0.125}},
        {{1.0, 0.1}},
        {{{{0.0, 0.0, 0.0}}, {{0.0, 0.0, 0.0}}}},
        {{{{1.0, 0.0}}, {{-1.0, 0.0}}}},
        {{-0.959497222838566, 0.959497222838566}},
        0.6630526707927568,
        {{-0.002551403194357129, 0.21776497493120325, 0.37259857290977405}},
        {{0.24416401511068592, 0.6592413233248713, -0.36728075467317756, 0.0,
          0.4972698022057531, 0.2497933192683016, 0.0}}},
       {5.0 / 3.0,
        2.0,
        {{1.08, 1.0}},
        {{0.95, 1.0}},
        {{{{0.4, 0.3, 0.2}}, {{-0.45, -0.2, 0.2}}}},
        {{{{0.3, 0.3}}, {{-0.7, 0.5}}}},
        {{-0.942104479323609, 0.9297132956845625}},
        6.2481389777192335,
        {{-0.5620583570789207, -0.04209178050367653, 0.4279261657544587}},
        {{-0.07185354894345244, 2.570058599963504, 2.218749061298215,
          -1.2703204822855305, -0.9602162278422235, 0.33783340814366375,
          -0.4365739731171125}}},
       {5.0 / 3.0,
        10.0,
        {{1.0, 1.0}},
        {{0.1, 0.1}},
        {{{{0.999, 0.0, 0.0}}, {{-0.999, 0.0, 0.0}}}},
        {{{{7.0, 7.0}}, {{-7.0, -7.0}}}},
        {{-0.9999973145784699, 0.9999973145784699}},
        1422.781822161568,
        {{-0.16270640407767784, 0.0, 0.16270640407767784}},
        {{0.0, 1335.9719378103914, 0.0, 0.0, 0.0, 2.568084465980764,
          2.568084465980764}}},
       {5.0 / 3.0,
        1.0,
        {{1.0, 0.9}},
        {{5.0, 5.3}},
        {{{{0.0, 0.3, 0.4}}, {{0.0, 0.0, 0.0}}}},
        {{{{6.0, 2.0}}, {{5.0, 2.0}}}},
        {{-0.9378577711694868, 0.9378577711694868}},
        21.011627858565,
        {{-0.1187350046143695, 0.04015409343272974, 0.16484703121488203}},
        {{0.048386494601070584, 20.08173961691133, -4.814746779747884,
          -0.5165704723617742, 1.0555860642363548, 0.08544702543784513,
          -0.17476878700786025}}}}};
  const double tolerance = 1.0e-10;
  const Approx speed_approx = Approx::custom().epsilon(tolerance).scale(1.0);
  for (size_t tube = 0; tube < shock_tubes.size(); ++tube) {
    CAPTURE(tube);
    const ShockTube& t = gsl::at(shock_tubes, tube);
    const Face face{ideal_gas_state(t.rho[0], t.pressure[0], t.velocity[0],
                                    t.field[0], t.adiabatic_index),
                    ideal_gas_state(t.rho[1], t.pressure[1], t.velocity[1],
                                    t.field[1], t.adiabatic_index),
                    t.normal_magnetic_field, t.adiabatic_index};
    const Setup s = setup(face);
    CHECK(s.left_speed == speed_approx(t.outer_speeds[0]));
    CHECK(s.right_speed == speed_approx(t.outer_speeds[1]));
    bool from_quadratic = false;
    const auto root = kernel_root(make_not_null(&from_quadratic), s, face);
    REQUIRE(root.has_value());
    CHECK_FALSE(from_quadratic);
    CHECK(root->total_pressure ==
          Approx::custom().epsilon(tolerance).scale(0.0)(t.root));
    CHECK(root->left.k[0] == speed_approx(t.wave_speeds[0]));
    CHECK(root->contact_speed == speed_approx(t.wave_speeds[1]));
    CHECK(root->right.k[0] == speed_approx(t.wave_speeds[2]));
    srmhd::StateVector flux{};
    const auto result =
        hlld::hlld_flux(make_not_null(&flux), face.left, face.right,
                        t.normal_magnetic_field, t.adiabatic_index, 0.0);
    CHECK(result.outcome == hlld::Outcome::FiveWave);
    const Approx flux_approx =
        Approx::custom().epsilon(tolerance).scale(s.scale);
    for (size_t i = 0; i < srmhd::number_of_components; ++i) {
      CAPTURE(i);
      CHECK(gsl::at(flux, i) == flux_approx(gsl::at(t.flux, i)));
    }
  }
}

// The tests against the reference, with a generator of their own.
void test_against_reference() {
  const pypp::SetupLocalPythonEnvironment local_python_env{
      "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections"};
  const ScopedFpeState disable_fpes(false);
  MAKE_GENERATOR(generator);
  for (const Family& family : families) {
    test_reference_family(make_not_null(&generator), family);
  }
  test_shock_tubes();
}
}  // namespace

SPECTRE_TEST_CASE("Unit.GrMhd.ValenciaDivClean.BoundaryCorrections.HlldKernel",
                  "[Unit][GrMhd]") {
  MAKE_GENERATOR(generator);
  test_jump_conditions(make_not_null(&generator));
  test_uniform_state(make_not_null(&generator));
  test_uniform_state_with_field_in_face(make_not_null(&generator));
  test_isolated_waves();
  test_vanishing_normal_field(make_not_null(&generator), false);
  test_vanishing_normal_field(make_not_null(&generator), true);
  test_ray_dependence(make_not_null(&generator));
  test_fallback();
  test_seed();
  test_against_reference();
}
