// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <optional>

namespace grmhd::ValenciaDivClean::BoundaryCorrections::FaceFrame_detail {
/*!
 * \brief The frame of the normal observer at a point of a face, in which a
 * special-relativistic Riemann solver solves the face problem on any
 * background.
 *
 * Every flux of the ValenciaDivClean system has the form
 * \f$F^i(\tilde U) = \sqrt{\gamma}\,[\alpha \hat F^i(U) - \beta^i U]\f$, where
 * \f$\hat F^i\f$ is the flux measured by the normal (Eulerian) observer and
 * contains neither the lapse nor the shift. With the spatial vectors written in
 * a triad that is orthonormal in the spatial metric and whose first leg is the
 * unit normal of the face, the problem at the face is the special-relativistic
 * one, and the coordinate face moves through the normal observer's frame with
 * the speed
 *
 * \f{align*}{
 * w = \frac{\beta^i n_i + n_i v_g^i}{\alpha},
 * \f}
 *
 * with \f$v_g\f$ the mesh velocity. The numerical flux is
 *
 * \f{align*}{
 * G = \alpha \sqrt{\gamma}\,
 *     \left[\hat F_\mathrm{ray} - w\, U_\mathrm{ray}\right],
 * \f}
 *
 * the flux and the state of the Riemann fan on the ray \f$x / t = w\f$. This
 * is a translation in the frame of the normal observer, not a Lorentz boost,
 * and the frame of \cite White2015omx. It needs no special case where
 * \f$|w| \geq 1\f$: the ray then lies outside the fan, and the flux is the
 * upwind state's.
 *
 * The frame of a face point is built from the geometry that both sides of the
 * face package, never from one side alone. The lapse and the spatial metric
 * are averaged; the unit normal covector and the normal shift, which each side
 * packages against its own outward normal, are averaged antisymmetrically,
 * and the normal is normalized in the averaged metric. The first transverse
 * leg is the part of the \f$x\f$ axis orthogonal to the normal, or of the
 * \f$y\f$ axis where the normal is within a cosine of 0.9 of the \f$x\f$ axis,
 * and the second is the cross product of the normal and the first in the
 * metric. Exchanging the two sides of the face then gives the frame rotated
 * by \f$\pi\f$ about \f$e_{(1)}\f$, to the last bit (`FaceFrame::reversed`).
 */
struct FaceFrame {
  /// The lapse \f$\alpha\f$.
  double lapse;
  /// \f$\beta^i n_i + n_i v_g^i\f$ along the frame's normal.
  double shift_dot_normal;
  /// The speed \f$w\f$ of the face in the frame of the normal observer.
  double face_speed;
  /// \f$\sqrt{\gamma}\f$ of the averaged spatial metric.
  double sqrt_det_spatial_metric;
  /// The triad \f$e_{(a)}^i\f$ as `legs[a][i]`; `legs[0]` is the unit normal
  /// vector \f$n^i\f$.
  std::array<std::array<double, 3>, 3> legs;
  /// The dual triad \f$e^{(a)}_i = \gamma_{ij} e_{(a)}^j\f$ as `duals[a][i]`;
  /// `duals[0]` is the unit normal covector \f$n_i\f$.
  std::array<std::array<double, 3>, 3> duals;

  /// The triad components \f$X^{(a)} = e^{(a)}_i X^i\f$ of a vector.
  std::array<double, 3> components(const std::array<double, 3>& vector) const;
  /// The vector \f$X^i = \sum_a c_a e_{(a)}^i\f$ with the triad components
  /// \f$c_a\f$.
  std::array<double, 3> vector(const std::array<double, 3>& components) const;
  /// The covector \f$X_i = \sum_a c_a e^{(a)}_i\f$ with the triad components
  /// \f$c_a\f$.
  std::array<double, 3> covector(const std::array<double, 3>& components) const;
  /// The frame of the same face point seen from the other side: the triad
  /// \f$(-e_{(0)}, e_{(1)}, -e_{(2)})\f$, with the opposite normal shift and
  /// face speed. It is the frame `make_face_frame` builds with the two sides
  /// exchanged, bit for bit.
  FaceFrame reversed() const;
  /// Whether the first nonzero component of the unit normal covector is
  /// negative.
  bool normal_is_lexicographically_negative() const;
};

/*!
 * \brief The frame of one face point, built from the geometry of its two
 * sides, or `std::nullopt` where it cannot be built.
 *
 * The spatial metrics are passed as their six independent components in the
 * order xx, xy, xz, yy, yz, zz. `shift_dot_normal_interior` and
 * `shift_dot_normal_exterior` are \f$\beta^i n_i + n_i v_g^i\f$ of each side
 * with its own outward unit normal covector, `normal_interior` and
 * `normal_exterior`. The frame cannot be built where the averaged lapse or
 * the determinant of the averaged spatial metric is not positive, where the
 * averaged normal has no positive norm, or where a value is not finite.
 */
std::optional<FaceFrame> make_face_frame(
    double lapse_interior, double lapse_exterior,
    double shift_dot_normal_interior, double shift_dot_normal_exterior,
    const std::array<double, 6>& spatial_metric_interior,
    const std::array<double, 6>& spatial_metric_exterior,
    const std::array<double, 3>& normal_interior,
    const std::array<double, 3>& normal_exterior);
}  // namespace grmhd::ValenciaDivClean::BoundaryCorrections::FaceFrame_detail
