// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/FaceRoutine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/FaceFrame.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/SpecialRelativisticMhd.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/ErrorHandling/FloatingPointExceptions.hpp"
#include "Utilities/Gsl.hpp"

namespace grmhd::ValenciaDivClean::BoundaryCorrections::FaceRoutine_detail {
namespace {
namespace srmhd = SpecialRelativisticMhd_detail;
using FaceFrame_detail::FaceFrame;

// The smallest width of an HLL fan that the fluxes divide by.
constexpr double minimum_width = 1.0e-30;

// The spatial metric at a point as (xx, xy, xz, yy, yz, zz), the storage of
// `make_face_frame`.
std::array<double, 6> metric_at(
    const tnsr::ii<DataVector, 3, Frame::Inertial>& metric, const size_t pt) {
  return {{get<0, 0>(metric)[pt], get<0, 1>(metric)[pt], get<0, 2>(metric)[pt],
           get<1, 1>(metric)[pt], get<1, 2>(metric)[pt],
           get<2, 2>(metric)[pt]}};
}

template <typename TensorType>
std::array<double, 3> components_at(const TensorType& tensor, const size_t pt) {
  return {{get<0>(tensor)[pt], get<1>(tensor)[pt], get<2>(tensor)[pt]}};
}

// The contraction of a covector with a vector.
double contract(const std::array<double, 3>& covector,
                const std::array<double, 3>& vector) {
  return covector[0] * vector[0] + covector[1] * vector[1] +
         covector[2] * vector[2];
}
}  // namespace

void boundary_terms(
    const gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_d,
    const gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_ye,
    const gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_tau,
    const gsl::not_null<tnsr::i<DataVector, 3, Frame::Inertial>*>
        boundary_correction_tilde_s,
    const gsl::not_null<tnsr::I<DataVector, 3, Frame::Inertial>*>
        boundary_correction_tilde_b,
    const gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_phi,
    const PackagedSide& interior_side, const PackagedSide& exterior_side,
    const Kernel& kernel, const double light_speed_density_cutoff,
    const dg::Formulation dg_formulation) {
  const PackagedSide& interior = interior_side;
  const PackagedSide& exterior = exterior_side;
  const size_t num_points = get(*interior.tilde_d).size();
  const bool weak = dg_formulation == dg::Formulation::WeakInertial;

  // The HLL flux of every variable. The divergence cleaning pair takes the
  // light-speed bounds and everything else the fast-magnetosonic bounds; the
  // exterior's speeds are along its own outward normal, hence their signs.
  // The bounds are coordinate speeds, so this is the HLL flux of the normal
  // observer sampled on the ray of the face.
  const DataVector light_max =
      max(0.0, get(*interior.largest_outgoing_char_speed),
          -get(*exterior.largest_ingoing_char_speed));
  const DataVector light_min =
      min(0.0, get(*interior.largest_ingoing_char_speed),
          -get(*exterior.largest_outgoing_char_speed));
  const DataVector fast_max = max(0.0, get(*interior.fast_outgoing_char_speed),
                                  -get(*exterior.fast_ingoing_char_speed));
  const DataVector fast_min = min(0.0, get(*interior.fast_ingoing_char_speed),
                                  -get(*exterior.fast_outgoing_char_speed));
  // The width and the product of each pair of bounds, the same for every
  // variable that takes the pair.
  DataVector light_width = light_max - light_min;
  DataVector fast_width = fast_max - fast_min;
  for (size_t pt = 0; pt < num_points; ++pt) {
    light_width[pt] = std::max(light_width[pt], minimum_width);
    fast_width[pt] = std::max(fast_width[pt], minimum_width);
  }
  const DataVector light_product = light_max * light_min;
  const DataVector fast_product = fast_max * fast_min;
  // The HLL flux between the bounds lambda_max and lambda_min, with their
  // width and product, written into `result`.
  const auto hll =
      [&weak](const gsl::not_null<DataVector*> result,
              const DataVector& lambda_max, const DataVector& lambda_min,
              const DataVector& width, const DataVector& product,
              const DataVector& u_int, const DataVector& normal_flux_int,
              const DataVector& u_ext, const DataVector& normal_flux_ext) {
        if (weak) {
          *result = (lambda_max * normal_flux_int +
                     lambda_min * normal_flux_ext + product * (u_ext - u_int)) /
                    width;
        } else {
          *result = (lambda_min * (normal_flux_int + normal_flux_ext) +
                     product * (u_ext - u_int)) /
                    width;
        }
      };
  // The same at one point, with the same arithmetic.
  const auto hll_at = [&weak](const double lambda_max, const double lambda_min,
                              const double width, const double product,
                              const double u_int, const double normal_flux_int,
                              const double u_ext,
                              const double normal_flux_ext) {
    if (weak) {
      return (lambda_max * normal_flux_int + lambda_min * normal_flux_ext +
              product * (u_ext - u_int)) /
             width;
    }
    return (lambda_min * (normal_flux_int + normal_flux_ext) +
            product * (u_ext - u_int)) /
           width;
  };
  hll(make_not_null(&get(*boundary_correction_tilde_d)), fast_max, fast_min,
      fast_width, fast_product, get(*interior.tilde_d),
      get(*interior.normal_dot_flux_tilde_d), get(*exterior.tilde_d),
      get(*exterior.normal_dot_flux_tilde_d));
  hll(make_not_null(&get(*boundary_correction_tilde_ye)), fast_max, fast_min,
      fast_width, fast_product, get(*interior.tilde_ye),
      get(*interior.normal_dot_flux_tilde_ye), get(*exterior.tilde_ye),
      get(*exterior.normal_dot_flux_tilde_ye));
  hll(make_not_null(&get(*boundary_correction_tilde_tau)), fast_max, fast_min,
      fast_width, fast_product, get(*interior.tilde_tau),
      get(*interior.normal_dot_flux_tilde_tau), get(*exterior.tilde_tau),
      get(*exterior.normal_dot_flux_tilde_tau));
  hll(make_not_null(&get(*boundary_correction_tilde_phi)), light_max, light_min,
      light_width, light_product, get(*interior.tilde_phi),
      get(*interior.normal_dot_flux_tilde_phi), get(*exterior.tilde_phi),
      get(*exterior.normal_dot_flux_tilde_phi));
  for (size_t i = 0; i < 3; ++i) {
    hll(make_not_null(&boundary_correction_tilde_s->get(i)), fast_max, fast_min,
        fast_width, fast_product, interior.tilde_s->get(i),
        interior.normal_dot_flux_tilde_s->get(i), exterior.tilde_s->get(i),
        exterior.normal_dot_flux_tilde_s->get(i));
    // The whole magnetic field with the light-speed bounds: the flux where
    // the frame of the face cannot be built and where the loop below does not
    // build it. Elsewhere the loop below splits the field.
    hll(make_not_null(&boundary_correction_tilde_b->get(i)), light_max,
        light_min, light_width, light_product, interior.tilde_b->get(i),
        interior.normal_dot_flux_tilde_b->get(i), exterior.tilde_b->get(i),
        exterior.normal_dot_flux_tilde_b->get(i));
  }

  // The kernel, point by point, in the frame of the normal observer. Trial
  // states of its iterations can divide by zero; the results propagate and
  // fail its tests.
  const ScopedFpeState disable_fpes(false);
  for (size_t pt = 0; pt < num_points; ++pt) {
    // At or below the density cutoff the point keeps the HLL flux of every
    // variable computed above. A side at those densities packages its light
    // speeds as both of its pairs of bounds. Where the face's two pairs of
    // bounds then agree, as when the two sides share the metric, the split of
    // the field below would change its flux only by round-off: the point
    // keeps the whole field between the light-speed bounds, and the frame is
    // not built.
    const bool below_density_cutoff =
        get(*interior.rest_mass_density)[pt] <= light_speed_density_cutoff or
        get(*exterior.rest_mass_density)[pt] <= light_speed_density_cutoff;
    if (below_density_cutoff and fast_max[pt] == light_max[pt] and
        fast_min[pt] == light_min[pt]) {
      continue;
    }
    const std::optional<FaceFrame> frame = FaceFrame_detail::make_face_frame(
        get(*interior.interface_lapse)[pt], get(*exterior.interface_lapse)[pt],
        get(*interior.interface_shift_plus_mesh_velocity_dot_normal)[pt],
        get(*exterior.interface_shift_plus_mesh_velocity_dot_normal)[pt],
        metric_at(*interior.interface_spatial_metric, pt),
        metric_at(*exterior.interface_spatial_metric, pt),
        components_at(*interior.interface_unit_normal, pt),
        components_at(*exterior.interface_unit_normal, pt));
    if (not frame.has_value()) {
      continue;
    }

    // The HLL flux of the magnetic field, in the element's orientation: its
    // normal part B_n = n_i B^i belongs to the divergence cleaning pair and
    // takes the light-speed bounds, the rest the fast bounds; the normal part
    // is projected with the normal covector and recombined with the normal
    // vector.
    {
      const std::array<double, 3>& normal_covector = frame->duals[0];
      const std::array<double, 3>& normal_vector = frame->legs[0];
      const std::array<double, 3> b_int = components_at(*interior.tilde_b, pt);
      const std::array<double, 3> b_ext = components_at(*exterior.tilde_b, pt);
      const std::array<double, 3> flux_int =
          components_at(*interior.normal_dot_flux_tilde_b, pt);
      const std::array<double, 3> flux_ext =
          components_at(*exterior.normal_dot_flux_tilde_b, pt);
      const double normal_b_int = contract(normal_covector, b_int);
      const double normal_b_ext = contract(normal_covector, b_ext);
      const double normal_flux_normal_b_int =
          contract(normal_covector, flux_int);
      const double normal_flux_normal_b_ext =
          contract(normal_covector, flux_ext);
      const double normal_part =
          hll_at(light_max[pt], light_min[pt], light_width[pt],
                 light_product[pt], normal_b_int, normal_flux_normal_b_int,
                 normal_b_ext, normal_flux_normal_b_ext);
      for (size_t i = 0; i < 3; ++i) {
        const double transverse_part =
            hll_at(fast_max[pt], fast_min[pt], fast_width[pt], fast_product[pt],
                   gsl::at(b_int, i) - normal_b_int * gsl::at(normal_vector, i),
                   gsl::at(flux_int, i) -
                       normal_flux_normal_b_int * gsl::at(normal_vector, i),
                   gsl::at(b_ext, i) - normal_b_ext * gsl::at(normal_vector, i),
                   gsl::at(flux_ext, i) -
                       normal_flux_normal_b_ext * gsl::at(normal_vector, i));
        boundary_correction_tilde_b->get(i)[pt] =
            normal_part * gsl::at(normal_vector, i) + transverse_part;
      }
    }

    // At or below the density cutoff, where the face's two pairs of bounds
    // differ, the point keeps the HLL flux with the field split. Nothing below
    // is needed there, so the cutoff is tested before the frame is turned and
    // the states are transformed into it.
    if (below_density_cutoff) {
      continue;
    }

    // The face is solved along the unit normal covector that is
    // lexicographically positive, with the side behind it as the left state,
    // in the frame turned with it.
    const bool flip = frame->normal_is_lexicographically_negative();
    const FaceFrame canonical = flip ? frame->reversed() : *frame;
    const double sign = flip ? -1.0 : 1.0;
    const PackagedSide& left = flip ? exterior : interior;
    const PackagedSide& right = flip ? interior : exterior;
    const std::array<double, 3> velocity_left =
        canonical.components(components_at(*left.spatial_velocity, pt));
    const std::array<double, 3> velocity_right =
        canonical.components(components_at(*right.spatial_velocity, pt));
    // The densitized fields in the triad.
    const std::array<double, 3> b_left =
        canonical.components(components_at(*left.tilde_b, pt));
    const std::array<double, 3> b_right =
        canonical.components(components_at(*right.tilde_b, pt));
    // The flux of the normal field along the normal: each side packaged its
    // flux along its own outward normal, which is this normal on the left and
    // the opposite one on the right.
    const double normal_flux_left = contract(
        canonical.duals[0], components_at(*left.normal_dot_flux_tilde_b, pt));
    const double normal_flux_right = -contract(
        canonical.duals[0], components_at(*right.normal_dot_flux_tilde_b, pt));
    // The fan of the divergence cleaning pair. The normal field of the solver
    // is its state on the ray of the face: the middle state while the face is
    // inside the light cone, the upwind side's field outside it. The flux of
    // the normal field is the pair's flux through the face.
    const double pair_right_speed =
        std::max(get(*left.largest_outgoing_char_speed)[pt],
                 -get(*right.largest_ingoing_char_speed)[pt]);
    const double pair_left_speed =
        std::min(get(*left.largest_ingoing_char_speed)[pt],
                 -get(*right.largest_outgoing_char_speed)[pt]);
    const double normal_field =
        pair_left_speed >= 0.0
            ? b_left[0]
            : (pair_right_speed <= 0.0
                   ? b_right[0]
                   : (pair_right_speed * b_right[0] -
                      pair_left_speed * b_left[0] + normal_flux_left -
                      normal_flux_right) /
                         std::max(pair_right_speed - pair_left_speed,
                                  minimum_width));
    const double clamped_right_speed = std::max(0.0, pair_right_speed);
    const double clamped_left_speed = std::min(0.0, pair_left_speed);
    const double normal_field_flux =
        (clamped_right_speed * normal_flux_left -
         clamped_left_speed * normal_flux_right +
         clamped_right_speed * clamped_left_speed * (b_right[0] - b_left[0])) /
        std::max(clamped_right_speed - clamped_left_speed, minimum_width);

    const auto is_admissible = [&pt](const PackagedSide& side,
                                     const std::array<double, 3>& velocity) {
      return get(*side.rest_mass_density)[pt] > 0.0 and
             get(*side.specific_internal_energy)[pt] > 0.0 and
             get(*side.pressure)[pt] > 0.0 and
             square(velocity[0]) + square(velocity[1]) + square(velocity[2]) <
                 1.0;
    };
    if (not(is_admissible(left, velocity_left) and
            is_admissible(right, velocity_right))) {
      continue;
    }
    // The solver takes the field B^i = TildeB^i / sqrt(gamma).
    const double inverse_sqrt_det = 1.0 / canonical.sqrt_det_spatial_metric;
    const auto state = [&pt, &inverse_sqrt_det](
                           const PackagedSide& side,
                           const std::array<double, 3>& velocity,
                           const std::array<double, 3>& b) {
      return srmhd::PrimitiveState{
          get(*side.rest_mass_density)[pt],
          get(*side.specific_internal_energy)[pt],
          get(*side.pressure)[pt],
          get(*side.sound_speed_squared)[pt],
          velocity,
          {{b[1] * inverse_sqrt_det, b[2] * inverse_sqrt_det}}};
    };
    // The mean of 1 + p / (rho epsilon), the adiabatic index of an ideal gas
    const auto pressure_over_internal_energy = [&pt](const PackagedSide& side) {
      return get(*side.pressure)[pt] /
             (get(*side.rest_mass_density)[pt] *
              get(*side.specific_internal_energy)[pt]);
    };
    const double adiabatic_index =
        1.0 + 0.5 * (pressure_over_internal_energy(left) +
                     pressure_over_internal_energy(right));
    srmhd::StateVector flux{};
    kernel.solve(make_not_null(&flux), state(left, velocity_left, b_left),
                 state(right, velocity_right, b_right),
                 normal_field * inverse_sqrt_det, adiabatic_index,
                 canonical.face_speed);
    if (not std::all_of(flux.begin(), flux.end(),
                        [](const double f) { return std::isfinite(f); })) {
      continue;
    }
    // Back to the element's own outward normal and to the coordinate frame:
    // the solver's flux times alpha sqrt(gamma), the flux of the momentum as a
    // covector and that of the field as a vector, whose normal part is the
    // flux of the divergence cleaning pair.
    const double scale =
        sign * canonical.lapse * canonical.sqrt_det_spatial_metric;
    get(*boundary_correction_tilde_d)[pt] =
        scale * flux[srmhd::density_index] -
        (weak ? 0.0 : get(*interior.normal_dot_flux_tilde_d)[pt]);
    get(*boundary_correction_tilde_tau)[pt] =
        scale * flux[srmhd::energy_index] -
        (weak ? 0.0 : get(*interior.normal_dot_flux_tilde_tau)[pt]);
    const std::array<double, 3> momentum_flux = canonical.covector(
        {{scale * flux[srmhd::normal_momentum_index],
          scale * flux[srmhd::first_transverse_momentum_index],
          scale * flux[srmhd::second_transverse_momentum_index]}});
    const std::array<double, 3> field_flux = canonical.vector(
        {{sign * normal_field_flux,
          scale * flux[srmhd::first_transverse_field_index],
          scale * flux[srmhd::second_transverse_field_index]}});
    for (size_t i = 0; i < 3; ++i) {
      boundary_correction_tilde_s->get(i)[pt] =
          gsl::at(momentum_flux, i) -
          (weak ? 0.0 : interior.normal_dot_flux_tilde_s->get(i)[pt]);
      boundary_correction_tilde_b->get(i)[pt] =
          gsl::at(field_flux, i) -
          (weak ? 0.0 : interior.normal_dot_flux_tilde_b->get(i)[pt]);
    }
  }
}
}  // namespace grmhd::ValenciaDivClean::BoundaryCorrections::FaceRoutine_detail
