// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/SpecialRelativisticMhd.hpp"
#include "Utilities/Gsl.hpp"

// Faces for the tests of the HLLD and HLLx kernels, and what their tests
// against the reference SpecialRelativisticMhdReference.py share.
namespace TestHelpers::grmhd::ValenciaDivClean::BoundaryCorrections {
namespace srmhd = ::grmhd::ValenciaDivClean::SpecialRelativisticMhd_detail;

inline srmhd::PrimitiveState ideal_gas_state(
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
inline Face random_face(const gsl::not_null<std::mt19937*> generator,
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

// A primitive state as the reference takes it,
// (rho, epsilon, p, c_s^2, v^n, v^t1, v^t2, B^t1, B^t2).
inline std::array<double, 9> reference_state(
    const srmhd::PrimitiveState& state) {
  return {{state.rest_mass_density, state.specific_internal_energy,
           state.pressure, state.sound_speed_squared, state.velocity[0],
           state.velocity[1], state.velocity[2],
           state.transverse_magnetic_field[0],
           state.transverse_magnetic_field[1]}};
}

// The inputs of a face to 17 digits, for the message of a failed check.
inline std::string describe(const Face& face) {
  std::ostringstream stream;
  stream << std::setprecision(17) << "left (";
  for (const auto* state : {&face.left, &face.right}) {
    const auto values = reference_state(*state);
    for (size_t i = 0; i < values.size(); ++i) {
      stream << (i == 0 ? "" : ", ") << gsl::at(values, i);
    }
    stream << (state == &face.left ? "), right (" : ")");
  }
  stream << ", B^n " << face.normal_magnetic_field << ", adiabatic index "
         << face.adiabatic_index;
  return stream.str();
}

// A root of the HLLD residual at which the two rotational speeds nearly
// coincide is the spurious root, where the field between the rotational waves
// diverges: the fan there is no solution, and the kernels can accept it at
// strong fields and as the normal field vanishes. Elsewhere the difference of
// the rotational speeds is not small; for |B^n| >= 1e-5 this rule tells the
// two kinds apart.
inline constexpr double genuine_root_factor = 1.0e-6;

inline bool is_genuine_root(const double rotational_speed_difference,
                            const double normal_magnetic_field) {
  return std::abs(rotational_speed_difference) >
         genuine_root_factor * std::abs(normal_magnetic_field);
}

// The rays at the midpoints of the regions between consecutive wave speeds,
// except in a region narrower than this fraction of the fan's width (the
// last speed minus the first), where round-off in the speeds would decide the
// region.
inline constexpr double narrow_region_fraction = 2.0e-4;

template <size_t NumberOfSpeeds>
std::vector<double> midpoint_rays(
    const std::array<double, NumberOfSpeeds>& speeds) {
  const double width = speeds.back() - speeds.front();
  std::vector<double> rays{};
  for (size_t region = 0; region + 1 < NumberOfSpeeds; ++region) {
    const double lower = gsl::at(speeds, region);
    const double upper = gsl::at(speeds, region + 1);
    if (upper - lower < narrow_region_fraction * width) {
      continue;
    }
    rays.push_back(0.5 * (lower + upper));
  }
  return rays;
}
}  // namespace TestHelpers::grmhd::ValenciaDivClean::BoundaryCorrections
