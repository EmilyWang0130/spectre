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

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/SpecialRelativisticMhd.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/ConservativeFromPrimitive.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Fluxes.hpp"
#include "Framework/TestHelpers.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Literals.hpp"

namespace {
namespace srmhd = grmhd::ValenciaDivClean::SpecialRelativisticMhd_detail;

// A random ideal-gas state and normal field: densities over four decades,
// p / rho from 1e-4 to 10, speeds up to 0.95, a field between a hundredth
// and a hundred times sqrt(p).
srmhd::PrimitiveState random_state(
    const gsl::not_null<double*> normal_magnetic_field,
    const gsl::not_null<double*> adiabatic_index,
    const gsl::not_null<std::mt19937*> generator) {
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::uniform_real_distribution<double> symmetric(-1.0, 1.0);
  const std::array<double, 3> indices{{4.0 / 3.0, 5.0 / 3.0, 2.0}};
  *adiabatic_index =
      gsl::at(indices, static_cast<size_t>(3.0 * unit(*generator)) % 3);
  const double rho = std::pow(10.0, -3.0 + 4.0 * unit(*generator));
  const double pressure = rho * std::pow(10.0, -4.0 + 5.0 * unit(*generator));
  std::array<double, 3> velocity{
      {symmetric(*generator), symmetric(*generator), symmetric(*generator)}};
  const double speed = 0.95 * unit(*generator) /
                       std::sqrt(square(velocity[0]) + square(velocity[1]) +
                                 square(velocity[2]));
  for (auto& component : velocity) {
    component *= speed;
  }
  const double field_scale =
      std::sqrt(pressure) * std::pow(10.0, -2.0 + 4.0 * unit(*generator));
  *normal_magnetic_field = field_scale * symmetric(*generator);
  const double epsilon = pressure / ((*adiabatic_index - 1.0) * rho);
  return {rho,
          epsilon,
          pressure,
          *adiabatic_index * pressure / (rho * (1.0 + epsilon) + pressure),
          velocity,
          {{field_scale * symmetric(*generator),
            field_scale * symmetric(*generator)}}};
}

// The state vector and its flux against the system's own conservative
// variables and fluxes in flat space, with the normal along x.
void test_state_and_flux(const gsl::not_null<std::mt19937*> generator) {
  for (size_t sample = 0; sample < 1000; ++sample) {
    double b_n = 0.0;
    double adiabatic_index = 0.0;
    const srmhd::PrimitiveState state = random_state(
        make_not_null(&b_n), make_not_null(&adiabatic_index), generator);
    srmhd::StateVector u{};
    srmhd::StateVector f{};
    const double total_pressure =
        srmhd::state_and_flux(make_not_null(&u), make_not_null(&f), state, b_n);

    const Scalar<DataVector> rho{1_st, state.rest_mass_density};
    const Scalar<DataVector> epsilon{1_st, state.specific_internal_energy};
    const Scalar<DataVector> pressure{1_st, state.pressure};
    const Scalar<DataVector> electron_fraction{1_st, 0.1};
    const Scalar<DataVector> phi{1_st, 0.0};
    const Scalar<DataVector> lapse{1_st, 1.0};
    const Scalar<DataVector> sqrt_det{1_st, 1.0};
    const tnsr::I<DataVector, 3> shift{1_st, 0.0};
    tnsr::I<DataVector, 3> velocity{1_st, 0.0};
    tnsr::I<DataVector, 3> field{1_st, 0.0};
    tnsr::ii<DataVector, 3> metric{1_st, 0.0};
    tnsr::II<DataVector, 3> inverse_metric{1_st, 0.0};
    double v_squared = 0.0;
    double b_squared = square(b_n);
    double b_dot_v = b_n * state.velocity[0];
    for (size_t i = 0; i < 3; ++i) {
      velocity.get(i) = gsl::at(state.velocity, i);
      field.get(i) =
          i == 0 ? b_n : gsl::at(state.transverse_magnetic_field, i - 1);
      metric.get(i, i) = 1.0;
      inverse_metric.get(i, i) = 1.0;
      v_squared += square(gsl::at(state.velocity, i));
      if (i > 0) {
        b_squared += square(gsl::at(state.transverse_magnetic_field, i - 1));
        b_dot_v += gsl::at(state.transverse_magnetic_field, i - 1) *
                   gsl::at(state.velocity, i);
      }
    }
    const Scalar<DataVector> lorentz_factor{1_st,
                                            1.0 / std::sqrt(1.0 - v_squared)};
    Scalar<DataVector> tilde_d{};
    Scalar<DataVector> tilde_ye{};
    Scalar<DataVector> tilde_tau{};
    tnsr::i<DataVector, 3> tilde_s{};
    tnsr::I<DataVector, 3> tilde_b{};
    Scalar<DataVector> tilde_phi{};
    grmhd::ValenciaDivClean::ConservativeFromPrimitive::apply(
        make_not_null(&tilde_d), make_not_null(&tilde_ye),
        make_not_null(&tilde_tau), make_not_null(&tilde_s),
        make_not_null(&tilde_b), make_not_null(&tilde_phi), rho,
        electron_fraction, epsilon, pressure, velocity, lorentz_factor, field,
        sqrt_det, metric, phi);
    tnsr::I<DataVector, 3> flux_d{};
    tnsr::I<DataVector, 3> flux_ye{};
    tnsr::I<DataVector, 3> flux_tau{};
    tnsr::Ij<DataVector, 3> flux_s{};
    tnsr::IJ<DataVector, 3> flux_b{};
    tnsr::I<DataVector, 3> flux_phi{};
    grmhd::ValenciaDivClean::ComputeFluxes::apply(
        make_not_null(&flux_d), make_not_null(&flux_ye),
        make_not_null(&flux_tau), make_not_null(&flux_s),
        make_not_null(&flux_b), make_not_null(&flux_phi), tilde_d, tilde_ye,
        tilde_tau, tilde_s, tilde_b, tilde_phi, lapse, shift, sqrt_det, metric,
        inverse_metric, pressure, velocity, lorentz_factor, field);

    // The energy is a small difference of large terms at large Lorentz
    // factors and strong fields, so compare on the scale of those terms.
    const Approx local_approx = Approx::custom().epsilon(1.0e-12).scale(
        get(tilde_d)[0] + std::abs(get(tilde_tau)[0]) + b_squared);
    CHECK(u[srmhd::density_index] == local_approx(get(tilde_d)[0]));
    CHECK(u[srmhd::energy_index] == local_approx(get(tilde_tau)[0]));
    CHECK(f[srmhd::density_index] == local_approx(get<0>(flux_d)[0]));
    CHECK(f[srmhd::energy_index] == local_approx(get<0>(flux_tau)[0]));
    for (size_t i = 0; i < 3; ++i) {
      CHECK(gsl::at(u, srmhd::normal_momentum_index + i) ==
            local_approx(tilde_s.get(i)[0]));
      CHECK(gsl::at(f, srmhd::normal_momentum_index + i) ==
            local_approx(flux_s.get(0, i)[0]));
    }
    for (size_t i = 0; i < 2; ++i) {
      CHECK(gsl::at(u, srmhd::first_transverse_field_index + i) ==
            gsl::at(state.transverse_magnetic_field, i));
      CHECK(gsl::at(f, srmhd::first_transverse_field_index + i) ==
            local_approx(flux_b.get(0, i + 1)[0]));
    }
    CHECK(total_pressure ==
          local_approx(state.pressure + 0.5 * (b_squared * (1.0 - v_squared) +
                                               square(b_dot_v))));
  }
}

// Polynomials in the speed of degree four or less: the coefficients of
// 1, lambda, ..., lambda^4.
using Polynomial = std::array<double, 5>;

Polynomial product(const Polynomial& p, const Polynomial& q) {
  Polynomial result{};
  for (size_t i = 0; i < result.size(); ++i) {
    for (size_t j = 0; i + j < result.size(); ++j) {
      gsl::at(result, i + j) += gsl::at(p, i) * gsl::at(q, j);
    }
  }
  return result;
}

// The magnetosonic quartic of SpecialRelativisticMhd.hpp from the products of
// its factors: rho h (1 - c_s^2) a^4 - (b^2 + rho h c_s^2) a^2 G
// + c_s^2 (b^n - lambda b^0)^2 G, with a = W (v_n - lambda) and
// G = 1 - lambda^2.
Polynomial magnetosonic_quartic(const srmhd::PrimitiveState& state,
                                const double b_n) {
  const auto& v = state.velocity;
  const auto& b_t = state.transverse_magnetic_field;
  const double v_squared = square(v[0]) + square(v[1]) + square(v[2]);
  const double b_squared = square(b_n) + square(b_t[0]) + square(b_t[1]);
  const double b_dot_v = b_n * v[0] + b_t[0] * v[1] + b_t[1] * v[2];
  const double lorentz_factor = 1.0 / std::sqrt(1.0 - v_squared);
  const double b_0 = lorentz_factor * b_dot_v;
  const double b_normal = b_n / lorentz_factor + b_0 * v[0];
  const double comoving_b_squared =
      b_squared * (1.0 - v_squared) + square(b_dot_v);
  const double enthalpy_density =
      state.rest_mass_density * (1.0 + state.specific_internal_energy) +
      state.pressure;
  const double sound_speed_squared = state.sound_speed_squared;
  const Polynomial a{{lorentz_factor * v[0], -lorentz_factor, 0.0, 0.0, 0.0}};
  const Polynomial g{{1.0, 0.0, -1.0, 0.0, 0.0}};
  const Polynomial field{{b_normal, -b_0, 0.0, 0.0, 0.0}};
  const Polynomial a_squared = product(a, a);
  const Polynomial a_fourth = product(a_squared, a_squared);
  const Polynomial a_squared_g = product(a_squared, g);
  const Polynomial field_squared_g = product(product(field, field), g);
  Polynomial result{};
  for (size_t k = 0; k < result.size(); ++k) {
    gsl::at(result, k) =
        enthalpy_density * (1.0 - sound_speed_squared) * gsl::at(a_fourth, k) -
        (comoving_b_squared + enthalpy_density * sound_speed_squared) *
            gsl::at(a_squared_g, k) +
        sound_speed_squared * gsl::at(field_squared_g, k);
  }
  return result;
}

// The value of the monic magnetosonic quartic at a speed, divided by the sum
// of the magnitudes of its coefficients. (Not of its terms at that speed: the
// round-off of a coefficient is set by the largest of the terms it is a sum
// of, so the measure must not shrink with the speed where a slow speed is
// close to zero.)
double relative_quartic_residual(const srmhd::PrimitiveState& state,
                                 const double b_n, const double speed) {
  const Polynomial coefficients = magnetosonic_quartic(state, b_n);
  double value = 1.0;
  double magnitude = 1.0;
  for (size_t power = 4; power-- > 0;) {
    const double coefficient = gsl::at(coefficients, power) / coefficients[4];
    value = value * speed + coefficient;
    magnitude += std::abs(coefficient);
  }
  return std::abs(value) / magnitude;
}

// The two Alfven speeds of a state along the normal, (left-going,
// right-going): v_n -+ (|B^n| / W) / (sqrt(w) W -+ sign(B^n) b^0), with
// w = rho h + b^2. The test checks them against their definition below.
std::array<double, 2> alfven_speeds(const srmhd::PrimitiveState& state,
                                    const double b_n) {
  const auto& v = state.velocity;
  const auto& b_t = state.transverse_magnetic_field;
  const double v_squared = square(v[0]) + square(v[1]) + square(v[2]);
  const double lorentz_factor = 1.0 / std::sqrt(1.0 - v_squared);
  const double b_dot_v = b_n * v[0] + b_t[0] * v[1] + b_t[1] * v[2];
  const double b_0 = lorentz_factor * b_dot_v;
  const double total_enthalpy =
      state.rest_mass_density * (1.0 + state.specific_internal_energy) +
      state.pressure +
      (square(b_n) + square(b_t[0]) + square(b_t[1])) * (1.0 - v_squared) +
      square(b_dot_v);
  const double sign = b_n > 0.0 ? 1.0 : -1.0;
  const double field = std::abs(b_n) / lorentz_factor;
  const double eta = std::sqrt(total_enthalpy) * lorentz_factor;
  return {
      {v[0] - field / (eta - sign * b_0), v[0] + field / (eta + sign * b_0)}};
}

void test_speeds(const gsl::not_null<std::mt19937*> generator) {
  for (size_t sample = 0; sample < 2000; ++sample) {
    double b_n = 0.0;
    double adiabatic_index = 0.0;
    const srmhd::PrimitiveState state = random_state(
        make_not_null(&b_n), make_not_null(&adiabatic_index), generator);
    CAPTURE(state.rest_mass_density);
    CAPTURE(state.pressure);
    CAPTURE(state.velocity);
    CAPTURE(state.transverse_magnetic_field);
    CAPTURE(b_n);
    const auto speeds = srmhd::magnetosonic_speeds(state, b_n);
    REQUIRE(speeds.has_value());
    const auto alfven = alfven_speeds(state, b_n);
    // fast <= Alfven <= slow <= v_n <= slow <= Alfven <= fast, each within
    // round-off
    const double slack = 1.0e-12;
    CHECK((*speeds)[0] >= -1.0);
    CHECK((*speeds)[0] <= alfven[0] + slack);
    CHECK(alfven[0] <= (*speeds)[1] + slack);
    CHECK((*speeds)[1] <= state.velocity[0] + slack);
    CHECK(state.velocity[0] <= (*speeds)[2] + slack);
    CHECK((*speeds)[2] <= alfven[1] + slack);
    CHECK(alfven[1] <= (*speeds)[3] + slack);
    CHECK((*speeds)[3] <= 1.0);
    for (const double speed : *speeds) {
      CHECK(relative_quartic_residual(state, b_n, speed) < 1.0e-10);
    }
    // the bounds of the fast speeds lie outside them, within the light cone
    const auto bounds = srmhd::fast_speed_bounds(state, b_n);
    REQUIRE(bounds.has_value());
    CHECK((*bounds)[0] >= -1.0);
    CHECK((*bounds)[0] <= (*speeds)[0] + slack);
    CHECK((*speeds)[3] <= (*bounds)[1] + slack);
    CHECK((*bounds)[1] <= 1.0);
    // The Alfven speeds are the roots of (b^n - lambda b^0)^2 = w a^2.
    const auto& v = state.velocity;
    const auto& b_t = state.transverse_magnetic_field;
    const double v_squared = square(v[0]) + square(v[1]) + square(v[2]);
    const double lorentz_factor = 1.0 / std::sqrt(1.0 - v_squared);
    const double b_dot_v = b_n * v[0] + b_t[0] * v[1] + b_t[1] * v[2];
    const double b_0 = lorentz_factor * b_dot_v;
    const double b_normal = b_n / lorentz_factor + b_0 * v[0];
    const double total_enthalpy =
        state.rest_mass_density * (1.0 + state.specific_internal_energy) +
        state.pressure +
        (square(b_n) + square(b_t[0]) + square(b_t[1])) * (1.0 - v_squared) +
        square(b_dot_v);
    // Where the normal field is a small part of the field, b^n - lambda b^0
    // is a small difference of its two terms: compare on their scale.
    const Approx alfven_approx = Approx::custom().epsilon(1.0e-12).scale(
        square(std::abs(b_normal) + std::abs(b_0)) + total_enthalpy);
    for (const double speed : alfven) {
      const double field = b_normal - speed * b_0;
      const double a = lorentz_factor * (v[0] - speed);
      CHECK(square(field) == alfven_approx(total_enthalpy * square(a)));
    }
  }
}

void test_special_speeds() {
  const double adiabatic_index = 5.0 / 3.0;
  const double rho = 1.3;
  const double pressure = 0.7;
  const double epsilon = pressure / ((adiabatic_index - 1.0) * rho);
  const double enthalpy_density = rho * (1.0 + epsilon) + pressure;
  const double sound_speed_squared =
      adiabatic_index * pressure / enthalpy_density;
  {
    INFO("no field: the hydrodynamic speeds, and both slow speeds at v_n");
    const std::array<double, 3> v{{0.3, -0.4, 0.2}};
    const srmhd::PrimitiveState state{
        rho, epsilon, pressure, sound_speed_squared, v, {{0.0, 0.0}}};
    const auto speeds = srmhd::magnetosonic_speeds(state, 0.0);
    REQUIRE(speeds.has_value());
    const double v_squared = square(v[0]) + square(v[1]) + square(v[2]);
    const double root = std::sqrt(sound_speed_squared * (1.0 - v_squared) *
                                  (1.0 - v_squared * sound_speed_squared -
                                   square(v[0]) * (1.0 - sound_speed_squared)));
    const double denominator = 1.0 - v_squared * sound_speed_squared;
    CHECK((*speeds)[0] ==
          approx((v[0] * (1.0 - sound_speed_squared) - root) / denominator));
    CHECK((*speeds)[3] ==
          approx((v[0] * (1.0 - sound_speed_squared) + root) / denominator));
    CHECK((*speeds)[1] == v[0]);
    CHECK((*speeds)[2] == v[0]);
    // without a field the bounds are the fast speeds
    const auto bounds = srmhd::fast_speed_bounds(state, 0.0);
    REQUIRE(bounds.has_value());
    CHECK((*bounds)[0] == approx((*speeds)[0]));
    CHECK((*bounds)[1] == approx((*speeds)[3]));
  }
  {
    INFO("at rest, the field in the face: the bounds are the fast speeds");
    const std::array<double, 3> at_rest{{0.0, 0.0, 0.0}};
    const srmhd::PrimitiveState state{
        rho, epsilon, pressure, sound_speed_squared, at_rest, {{0.8, -0.5}}};
    const auto speeds = srmhd::magnetosonic_speeds(state, 0.0);
    REQUIRE(speeds.has_value());
    const auto bounds = srmhd::fast_speed_bounds(state, 0.0);
    REQUIRE(bounds.has_value());
    CHECK((*bounds)[0] == approx((*speeds)[0]));
    CHECK((*bounds)[1] == approx((*speeds)[3]));
  }
  {
    INFO("cold and unmagnetized: every speed is v_n");
    const srmhd::PrimitiveState state{
        rho, 0.0, 0.0, 0.0, {{0.3, -0.4, 0.2}}, {{0.0, 0.0}}};
    const auto speeds = srmhd::magnetosonic_speeds(state, 0.0);
    REQUIRE(speeds.has_value());
    for (const double speed : *speeds) {
      CHECK(speed == 0.3);
    }
  }
  {
    INFO("at rest, the field along the normal: the sound and Alfven speeds");
    for (const double b_n : {0.4, -3.0}) {
      const srmhd::PrimitiveState state{rho,
                                        epsilon,
                                        pressure,
                                        sound_speed_squared,
                                        {{0.0, 0.0, 0.0}},
                                        {{0.0, 0.0}}};
      const auto speeds = srmhd::magnetosonic_speeds(state, b_n);
      REQUIRE(speeds.has_value());
      const double alfven =
          std::abs(b_n) / std::sqrt(enthalpy_density + square(b_n));
      const double sound = std::sqrt(sound_speed_squared);
      CHECK((*speeds)[3] == approx(std::max(alfven, sound)));
      CHECK((*speeds)[2] == approx(std::min(alfven, sound)));
      CHECK((*speeds)[1] == approx(-std::min(alfven, sound)));
      CHECK((*speeds)[0] == approx(-std::max(alfven, sound)));
      // the bounds take c_s^2 + v_A^2 (1 - c_s^2), above both
      const auto bounds = srmhd::fast_speed_bounds(state, b_n);
      REQUIRE(bounds.has_value());
      const double bound = std::sqrt(
          sound_speed_squared + square(alfven) * (1.0 - sound_speed_squared));
      CHECK((*bounds)[0] == approx(-bound));
      CHECK((*bounds)[1] == approx(bound));
      CHECK(bound > std::max(alfven, sound));
    }
  }
  {
    INFO("no normal field: both slow speeds at v_n");
    const srmhd::PrimitiveState state{rho,
                                      epsilon,
                                      pressure,
                                      sound_speed_squared,
                                      {{0.3, -0.4, 0.2}},
                                      {{0.8, -0.5}}};
    const auto speeds = srmhd::magnetosonic_speeds(state, 0.0);
    REQUIRE(speeds.has_value());
    CHECK((*speeds)[1] == 0.3);
    CHECK((*speeds)[2] == 0.3);
    CHECK((*speeds)[0] < 0.3);
    CHECK((*speeds)[3] > 0.3);
  }
  {
    INFO("states without speeds");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const srmhd::PrimitiveState good{rho,
                                     epsilon,
                                     pressure,
                                     sound_speed_squared,
                                     {{0.3, -0.4, 0.2}},
                                     {{0.8, -0.5}}};
    srmhd::PrimitiveState bad = good;
    bad.velocity = {{0.8, 0.6, 0.1}};
    CHECK_FALSE(srmhd::magnetosonic_speeds(bad, 0.2).has_value());
    CHECK_FALSE(srmhd::fast_speed_bounds(bad, 0.2).has_value());
    bad = good;
    bad.sound_speed_squared = 1.5;
    CHECK_FALSE(srmhd::magnetosonic_speeds(bad, 0.2).has_value());
    bad = good;
    bad.sound_speed_squared = -0.1;
    CHECK_FALSE(srmhd::magnetosonic_speeds(bad, 0.2).has_value());
    bad = good;
    bad.rest_mass_density = -1.0;
    bad.specific_internal_energy = 0.0;
    bad.pressure = 0.0;
    CHECK_FALSE(srmhd::magnetosonic_speeds(bad, 0.2).has_value());
    bad = good;
    bad.pressure = nan;
    CHECK_FALSE(srmhd::magnetosonic_speeds(bad, 0.2).has_value());
    CHECK_FALSE(srmhd::magnetosonic_speeds(good, nan).has_value());
    CHECK_FALSE(srmhd::fast_speed_bounds(good, nan).has_value());
    CHECK(srmhd::magnetosonic_speeds(good, 0.2).has_value());
    CHECK(srmhd::fast_speed_bounds(good, 0.2).has_value());
  }
}

// The state and the flux of the HLL fan satisfy the jump conditions across
// both of its waves.
void test_hll(const gsl::not_null<std::mt19937*> generator) {
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  for (size_t sample = 0; sample < 100; ++sample) {
    double b_n = 0.0;
    double unused_b_n = 0.0;
    double adiabatic_index = 0.0;
    const auto left = random_state(make_not_null(&b_n),
                                   make_not_null(&adiabatic_index), generator);
    const auto right = random_state(make_not_null(&unused_b_n),
                                    make_not_null(&adiabatic_index), generator);
    srmhd::StateVector u_left{};
    srmhd::StateVector f_left{};
    srmhd::StateVector u_right{};
    srmhd::StateVector f_right{};
    srmhd::state_and_flux(make_not_null(&u_left), make_not_null(&f_left), left,
                          b_n);
    srmhd::state_and_flux(make_not_null(&u_right), make_not_null(&f_right),
                          right, b_n);
    const double left_speed = -unit(*generator);
    const double right_speed = unit(*generator);
    const auto u_hll = srmhd::hll_state(u_left, f_left, u_right, f_right,
                                        left_speed, right_speed);
    const auto f_hll = srmhd::hll_flux(u_left, f_left, u_right, f_right,
                                       left_speed, right_speed);
    // On a ray inside the fan, F - w U of the HLL state is the HLL flux of
    // the fan seen from the ray.
    const double ray_speed =
        left_speed + unit(*generator) * (right_speed - left_speed);
    const auto f_on_ray = srmhd::flux_on_ray(u_hll, f_hll, ray_speed);
    const auto f_seen_from_ray = srmhd::hll_flux(
        u_left, srmhd::flux_on_ray(u_left, f_left, ray_speed), u_right,
        srmhd::flux_on_ray(u_right, f_right, ray_speed), left_speed - ray_speed,
        right_speed - ray_speed);
    double scale = 0.0;
    for (size_t i = 0; i < srmhd::number_of_components; ++i) {
      scale = std::max(
          {scale, std::abs(gsl::at(u_left, i)), std::abs(gsl::at(u_right, i)),
           std::abs(gsl::at(f_left, i)), std::abs(gsl::at(f_right, i))});
    }
    const Approx local_approx = Approx::custom().epsilon(1.0e-11).scale(scale);
    for (size_t i = 0; i < srmhd::number_of_components; ++i) {
      CHECK(
          gsl::at(f_hll, i) - gsl::at(f_left, i) ==
          local_approx(left_speed * (gsl::at(u_hll, i) - gsl::at(u_left, i))));
      CHECK(gsl::at(f_right, i) - gsl::at(f_hll, i) ==
            local_approx(right_speed *
                         (gsl::at(u_right, i) - gsl::at(u_hll, i))));
      CHECK(gsl::at(f_on_ray, i) == local_approx(gsl::at(f_seen_from_ray, i)));
    }
  }
}

void test_total_pressure(const gsl::not_null<std::mt19937*> generator) {
  for (size_t sample = 0; sample < 2000; ++sample) {
    double b_n = 0.0;
    double adiabatic_index = 0.0;
    const srmhd::PrimitiveState state = random_state(
        make_not_null(&b_n), make_not_null(&adiabatic_index), generator);
    CAPTURE(state.rest_mass_density);
    CAPTURE(state.pressure);
    CAPTURE(state.velocity);
    CAPTURE(state.transverse_magnetic_field);
    CAPTURE(b_n);
    CAPTURE(adiabatic_index);
    srmhd::StateVector u{};
    srmhd::StateVector f{};
    const double total_pressure =
        srmhd::state_and_flux(make_not_null(&u), make_not_null(&f), state, b_n);
    const auto recovered =
        srmhd::ideal_gas_total_pressure(u, b_n, adiabatic_index);
    REQUIRE(recovered.has_value());
    // The gas pressure is recovered from the energy, of which it can be a
    // small part: allow the round-off of the energy's largest terms.
    const double b_squared = square(b_n) +
                             square(state.transverse_magnetic_field[0]) +
                             square(state.transverse_magnetic_field[1]);
    const Approx local_approx = Approx::custom().epsilon(1.0e-11).scale(
        u[srmhd::density_index] + std::abs(u[srmhd::energy_index]) + b_squared);
    CHECK(*recovered == local_approx(total_pressure));
  }
  {
    INFO("state vectors without a primitive state");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const srmhd::StateVector negative_density{
        {-1.0, 0.1, 0.0, 0.0, 1.0, 0.2, 0.0}};
    CHECK_FALSE(srmhd::ideal_gas_total_pressure(negative_density, 0.3, 2.0)
                    .has_value());
    // more momentum than the energy allows
    const srmhd::StateVector superluminal{{1.0, 50.0, 0.0, 0.0, 1.0, 0.2, 0.0}};
    CHECK_FALSE(
        srmhd::ideal_gas_total_pressure(superluminal, 0.3, 2.0).has_value());
    // less energy than the rest mass and the field carry
    const srmhd::StateVector negative_pressure{
        {1.0, 0.0, 0.0, 0.0, -0.5, 0.2, 0.0}};
    CHECK_FALSE(srmhd::ideal_gas_total_pressure(negative_pressure, 0.3, 2.0)
                    .has_value());
    const srmhd::StateVector not_a_number{{1.0, 0.1, 0.0, 0.0, nan, 0.2, 0.0}};
    CHECK_FALSE(
        srmhd::ideal_gas_total_pressure(not_a_number, 0.3, 2.0).has_value());
  }
}
}  // namespace

SPECTRE_TEST_CASE(
    "Unit.GrMhd.ValenciaDivClean.BoundaryCorrections.SpecialRelativisticMhd",
    "[Unit][GrMhd]") {
  MAKE_GENERATOR(generator);
  test_state_and_flux(make_not_null(&generator));
  test_speeds(make_not_null(&generator));
  test_special_speeds();
  test_hll(make_not_null(&generator));
  test_total_pressure(make_not_null(&generator));
}
