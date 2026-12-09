# Distributed under the MIT License.
# See LICENSE.txt for details.

# The calls of the tests of the HLLD and HLLx kernels into the independent
# reference, SpecialRelativisticMhdReference.py. The arguments arrive as lists
# and the results leave as flat lists of floats; nothing here computes. A
# primitive state is (rho, epsilon, p, c_s^2, v^n, v^t1, v^t2, B^t1, B^t2). A
# quantity the reference does not give is NaN, True is 1 and False is 0.

import numpy as np
import SpecialRelativisticMhdReference as reference

_NAN = float("nan")

# The conditions of `admissibility` and `order` of `hlld_fan`, in the order
# `hlld_fan` below returns them.
HLLD_ADMISSIBILITY = (
    "eq54 wL > p",
    "eq54 wR > p",
    "eq54 vx_aL > lamL",
    "eq54 vx_aR < lamR",
    "eq54 vx_cL > lamAL",
    "eq54 vx_cR < lamAR",
    "aL |v| < 1",
    "aR |v| < 1",
    "aL D > 0",
    "aR D > 0",
    "aL p - b2/2 > 0",
    "aR p - b2/2 > 0",
)
HLLD_ORDER = ("lamL < lamAL", "lamAL < lamC", "lamC < lamAR", "lamAR < lamR")

# The conditions of `admissibility` of `hllx_fan`, in the order `hllx_fan`
# below returns them.
HLLX_ADMISSIBILITY = (
    (
        "lamL < lamAL",
        "lamAL < lamSL",
        "lamSL < lamC",
        "lamC < lamSR",
        "lamSR < lamAR",
        "lamAR < lamR",
    )
    + tuple(
        name + condition
        for name in ("fL", "aL", "sL", "sR", "aR", "fR")
        for condition in (" |v| < 1", " D > 0", " p - b2/2 > 0", " w - b2 > 0")
    )
    + ("fL w > p", "fR w > p")
)


def _flag(value):
    return _NAN if value is None else float(bool(value))


def _floats(values):
    return [float(value) for value in np.ravel(values)]


def _ray_fluxes(fan, rays, ray_flux_from_fan):
    """F - w U of the fan on each ray w of `rays`, 7 numbers each, NaN where
    the fan fails."""
    if "failed" in fan:
        return [_NAN] * (7 * len(rays))
    result = []
    for w in rays:
        result += _floats(ray_flux_from_fan(fan, w))
    return result


def hlld_fan(left, right, bn, lam_l, lam_r, p, rays):
    """`hlld_fan` at the total pressure p, and its flux on each ray of `rays`.

    Returns [failed, degenerate, admissible, the conditions of
    HLLD_ADMISSIBILITY, those of HLLD_ORDER, then behind the left fast wave
    v (3), B^t (2), w, eta, K (3), the same behind the right fast wave,
    delta_K, Bc_hat (2), v^x_cL, v^x_cR, f, lam_c]: 46 numbers, then F - w U
    on each ray w of `rays` (`hlld_ray_flux_from_fan`), 7 numbers each.
    """
    with np.errstate(all="ignore"):
        fan = reference.hlld_fan(left, right, bn, lam_l, lam_r, p)
        fluxes = _ray_fluxes(fan, rays, reference.hlld_ray_flux_from_fan)
    if "failed" in fan:
        return [1.0] + [_NAN] * 45 + fluxes
    result = [0.0, float(fan["degenerate"]), float(fan["admissible"])]
    result += [_flag(fan["admissibility"][name]) for name in HLLD_ADMISSIBILITY]
    result += [_flag(fan["order"][name]) for name in HLLD_ORDER]
    for side in ("L", "R"):
        state = fan["X_a" + side]
        result += _floats(state[1:4]) + _floats(state[4:6])
        result += [float(fan["w_" + side]), float(fan["eta_" + side])]
        result += _floats(fan["K_" + side])
    result += [float(fan["delta_K"])] + _floats(fan["Bc_hat"])
    if fan["degenerate"]:
        result += [_NAN, _NAN]
    else:
        result += [float(fan["v_cL"][0]), float(fan["v_cR"][0])]
    result += [float(fan["f"]), float(fan["lam_c"])]
    return result + fluxes


def hlld_first_steps(left, right, bn, lam_l, lam_r, gamma):
    """The first steps of the solve from the two states: `outer_speeds` (2
    numbers); `hll_state` and `hll_flux` at the speeds lam_l and lam_r (7
    each); of `hll_seed_pressure` at those speeds, the root of eq. 55 (NaN
    where it is complex) and the total pressures of all ideal-gas states with
    the HLL state, however many there are."""
    with np.errstate(all="ignore"):
        speeds = reference.outer_speeds(left, right, bn)
        state = reference.hll_state(left, right, bn, lam_l, lam_r)
        flux = reference.hll_flux(left, right, bn, lam_l, lam_r)
        seed = reference.hll_seed_pressure(left, right, bn, lam_l, lam_r, gamma)
    root = _NAN if seed["p_quad"] is None else float(seed["p_quad"])
    result = _floats(speeds) + _floats(state) + _floats(flux) + [root]
    return result + [float(pressure) for pressure in seed["p_hll_all"]]


def magnetosonic_speeds(left, right, bn):
    """`magnetosonic_speeds` of the left state, then of the right state: 8
    numbers."""
    with np.errstate(all="ignore"):
        return _floats(reference.magnetosonic_speeds(left, bn)) + _floats(
            reference.magnetosonic_speeds(right, bn)
        )


def hllx_seed(left, right, bn, lam_l, lam_r, p):
    """`hllx_seed` of `hlld_fan` at the total pressure p (7 numbers), NaN
    where that fan fails or is degenerate."""
    with np.errstate(all="ignore"):
        fan = reference.hlld_fan(left, right, bn, lam_l, lam_r, p)
        if "failed" in fan or fan["degenerate"]:
            return [_NAN] * 7
        return _floats(reference.hllx_seed(fan))


def hllx_fan(left, right, bn, lam_l, lam_r, lam_sl, lam_sr, gamma, z, rays):
    """`hllx_fan` at the unknowns z, and its flux on each ray of `rays`.

    Returns [failed, admissible, the conditions of HLLX_ADMISSIBILITY, the
    states X_fL, X_aL, X_sL, X_sR, X_aR, X_fR (8 numbers each), lam_aL,
    lam_aR, lam_c, residual (7)]: 92 numbers, then F - w U on each ray w of
    `rays` (`hllx_ray_flux_from_fan`), 7 numbers each.
    """
    with np.errstate(all="ignore"):
        fan = reference.hllx_fan(
            left, right, bn, lam_l, lam_r, lam_sl, lam_sr, gamma, z
        )
        fluxes = _ray_fluxes(fan, rays, reference.hllx_ray_flux_from_fan)
    if "failed" in fan:
        return [1.0] + [_NAN] * 91 + fluxes
    result = [0.0, float(fan["admissible"])]
    result += [_flag(fan["admissibility"][name]) for name in HLLX_ADMISSIBILITY]
    for name in ("fL", "aL", "sL", "sR", "aR", "fR"):
        result += _floats(fan["X_" + name])
    result += [float(fan["lam_aL"]), float(fan["lam_aR"]), float(fan["lam_c"])]
    result += _floats(fan["residual"])
    return result + fluxes


def field_aligned_fluxes(left, right, bn, lam_l, lam_r, lam_sl, lam_sr, rays):
    """The contact speed `lam_star` of `field_aligned_parts`, then
    `field_aligned_ray_flux` on each ray w of `rays`, 7 numbers each: all NaN
    where there is no real contact speed."""
    with np.errstate(all="ignore"):
        parts = reference.field_aligned_parts(
            left, right, bn, lam_l, lam_r, lam_sl, lam_sr
        )
        if parts is None:
            return [_NAN] * (1 + 7 * len(rays))
        result = [float(parts["lam_star"])]
        for w in rays:
            result += _floats(
                reference.field_aligned_ray_flux(
                    left, right, bn, lam_l, lam_r, lam_sl, lam_sr, w
                )
            )
    return result
