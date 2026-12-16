# Distributed under the MIT License.
# See LICENSE.txt for details.

"""Reference for the unit tests of HLLD and HLLx in special-relativistic MHD.

Derived from the papers, not from any implementation:

* MUB09 -- Mignone, Ugliano & Bodo 2009, MNRAS 393, 1141, arXiv:0811.1483.
  Equation numbers below are the printed ones.
* MB05 -- Mignone & Bodo 2005, MNRAS 364, 126, arXiv:astro-ph/0506414 (the
  relativistic HLLC; used only in ``field_aligned_ray_flux``).
* The seven-wave HLLx fan, MUB09's fan with a slow front on each side of the
  contact, as documented with the HLLx kernel (``HllxKernel.hpp``); see
  ``hllx_fan``.
* The field-aligned branch, MB05's HLLC for the hydrodynamic variables with a
  star relation that carries the term Delta of MHD; see
  ``field_aligned_parts``.

Every function here was checked against an implementation of the same
equations in Mathematica, evaluated at 40 digits on the same double-precision
inputs.  Python 3.10 and numpy only.

Conventions
-----------
* One face in an orthonormal frame, c = 1, sqrt(4 pi) absorbed.  Index 0 of
  every 3-vector is the normal n, 1 and 2 are t1 and t2.  ``bn`` = B^n.
* A primitive state is ``prim = (rho, eps, p, cs2, vn, vt1, vt2, bt1, bt2)``,
  rho h = rho (1 + eps) + p.  The equation of state enters only through these
  numbers; ``gamma`` is used only for the HLL seed and the HLLx closure.
* The state vector is U = (D, S_n, S_t1, S_t2, tau, B^t1, B^t2), tau = E - D.
  Inside a fan MUB09 works with E ("E form"); converted at the end.
* A fan function returns F - w U on the ray x/t = w ("ray flux").
* Root finding is not done here: ``hlld_fan`` takes the total pressure p and
  ``hllx_fan`` takes the vector z.
"""

import numpy as np

E_X = np.array([1.0, 0.0, 0.0])
TAU = 4  # the energy slot


# ---------------------------------------------------------------- basics
def e_to_tau(v):
    """Replace the energy slot E by tau = E - D (for U, F or R)."""
    out = np.array(v, dtype=float)
    out[TAU] = out[TAU] - out[0]
    return out


def tau_to_e(v):
    out = np.array(v, dtype=float)
    out[TAU] = out[TAU] + out[0]
    return out


def b_squared(v, B):
    """b^mu b_mu = B^2 / W^2 + (v.B)^2 (MUB09 after eq. 4)."""
    return (B @ B) * (1.0 - v @ v) + (v @ B) ** 2


def prim_to_aux(prim, bn):
    """MUB09's eight unknowns (D, v^x, v^y, v^z, B^y, B^z, w, p) of a state:
    w = rho h + b^2 the total enthalpy, p = p_g + b^2/2 the total pressure."""
    rho, eps, p, cs2, vn, vt1, vt2, bt1, bt2 = prim
    v = np.array([vn, vt1, vt2])
    B = np.array([bn, bt1, bt2])
    b2 = b_squared(v, B)
    rho_h = rho * (1.0 + eps) + p
    lorentz = 1.0 / np.sqrt(1.0 - v @ v)
    return np.array(
        [rho * lorentz, vn, vt1, vt2, bt1, bt2, rho_h + b2, p + 0.5 * b2]
    )


def aux_state(X, bn):
    """MUB09 eq. 14: U = (D, w W^2 v^k - b^0 b^k, w W^2 - p - b^0 b^0, B^k),
    E form."""
    D, vx, vy, vz, by, bz, w, p = X
    v = np.array([vx, vy, vz])
    B = np.array([bn, by, bz])
    lorentz2 = 1.0 / (1.0 - v @ v)
    vB = v @ B
    # b^0 b^k = (v.B) B^k + W^2 (v.B)^2 v^k and b^0 b^0 = W^2 (v.B)^2 (eq. 4)
    m = w * lorentz2 * v - (vB * B + lorentz2 * vB**2 * v)
    E = w * lorentz2 - p - lorentz2 * vB**2
    return np.array([D, m[0], m[1], m[2], E, by, bz])


def aux_flux(X, bn):
    """MUB09 eq. 15: F = (D v^x, w W^2 v^k v^x - b^k b^x + p delta_kx,
    w W^2 v^x - b^0 b^x, B^k v^x - B^x v^k), E form."""
    D, vx, vy, vz, by, bz, w, p = X
    v = np.array([vx, vy, vz])
    B = np.array([bn, by, bz])
    lorentz2 = 1.0 / (1.0 - v @ v)
    vB = v @ B
    bk_bx = (
        B * bn / lorentz2 + vB * (B * vx + bn * v) + lorentz2 * vB**2 * v * vx
    )
    fm = w * lorentz2 * v * vx - bk_bx + p * E_X
    fE = w * lorentz2 * vx - (vB * bn + lorentz2 * vB**2 * vx)
    return np.array(
        [D * vx, fm[0], fm[1], fm[2], fE, by * vx - bn * vy, bz * vx - bn * vz]
    )


def state_and_flux(prim, bn):
    """U, F (tau form) and the total pressure p_T of a primitive state."""
    X = prim_to_aux(prim, bn)
    return e_to_tau(aux_state(X, bn)), e_to_tau(aux_flux(X, bn)), X[7]


def eta(side, bn, w):
    """MUB09 eq. 35: eta = -sign(B^x) sqrt(w) on the left, +sign(B^x) sqrt(w)
    on the right."""
    s = -1.0 if side == "L" else 1.0
    return s * np.sign(bn) * np.sqrt(w)


def c_eos_ideal(X, bn, gamma):
    """The ideal-gas closure of a state in MUB09's unknowns,
    C_EOS = w - b^2 - D/W - gamma/(gamma - 1) (p - b^2/2): zero for an
    ideal-gas state."""
    D, vx, vy, vz, by, bz, w, p = X
    v = np.array([vx, vy, vz])
    b2 = b_squared(v, np.array([bn, by, bz]))
    return (
        w
        - b2
        - D * np.sqrt(1.0 - v @ v)
        - gamma / (gamma - 1.0) * (p - 0.5 * b2)
    )


# ---------------------------------------------------------------- speeds
def magnetosonic_speeds(prim, bn):
    """The four roots of the magnetosonic quartic with the given c_s^2,

        rho h (1 - cs2) a^4 - (b^2 + rho h cs2) a^2 G + cs2 calB^2 G = 0,

    a = W (v_n - lam), calB = b^x - lam b^0, G = 1 - lam^2.  Sorted; the real
    parts.
    """
    rho, eps, p, cs2, vn, vt1, vt2, bt1, bt2 = prim
    v = np.array([vn, vt1, vt2])
    B = np.array([bn, bt1, bt2])
    rho_h = rho * (1.0 + eps) + p
    lorentz2 = 1.0 / (1.0 - v @ v)
    lorentz = np.sqrt(lorentz2)
    b0 = lorentz * (v @ B)
    bx = bn / lorentz + b0 * vn
    b2 = b_squared(v, B)
    P = np.polynomial.polynomial
    a2 = lorentz2 * np.array(
        [vn * vn, -2.0 * vn, 1.0]
    )  # W^2 (v_n - lam)^2, low to high
    calB2 = np.array([bx * bx, -2.0 * bx * b0, b0 * b0])  # (b^x - lam b^0)^2
    G = np.array([1.0, 0.0, -1.0])  # 1 - lam^2
    quartic = P.polysub(
        P.polysub(
            rho_h * (1.0 - cs2) * P.polymul(a2, a2),
            (b2 + rho_h * cs2) * P.polymul(a2, G),
        ),
        -cs2 * P.polymul(calB2, G),
    )
    if bn == 0.0:
        # a = W (v_n - lam) and calB = W (v.B) (v_n - lam): the slow pair is the
        # double root
        # v_n, taken out exactly (polyroots would give it only to sqrt(eps))
        quadratic, _ = P.polydiv(quartic, np.array([vn * vn, -2.0 * vn, 1.0]))
        return np.sort(np.concatenate([P.polyroots(quadratic).real, [vn, vn]]))
    roots = P.polyroots(quartic)
    return np.sort(roots.real)


def alfven_speeds(prim, bn):
    """The two Alfven speeds (b^x -+ sqrt(w) u^x)/(b^0 -+ sqrt(w) u^0),
    sorted."""
    X = prim_to_aux(prim, bn)
    v = X[1:4]
    B = np.array([bn, X[4], X[5]])
    lorentz = 1.0 / np.sqrt(1.0 - v @ v)
    b0 = lorentz * (v @ B)
    bx = bn / lorentz + b0 * v[0]
    sw = np.sqrt(X[6])
    u0, ux = lorentz, lorentz * v[0]
    return np.sort(
        np.array(
            [(bx - sw * ux) / (b0 - sw * u0), (bx + sw * ux) / (b0 + sw * u0)]
        )
    )


def fast_speed_bounds(prim, bn):
    """The speeds lam-, lam+ of the face that a speed a in the fluid frame
    becomes, with a^2 = cs2 + vA^2 (1 - cs2), vA^2 = b^2/(b^2 + rho h):

        lam+- = {v_n (1 - a^2) +- sqrt(a^2 (1 - v^2)
                 [1 - v^2 a^2 - v_n^2 (1 - a^2)])}/(1 - v^2 a^2).
    """
    rho, eps, p, cs2, vn, vt1, vt2, bt1, bt2 = prim
    v = np.array([vn, vt1, vt2])
    rho_h = rho * (1.0 + eps) + p
    b2 = b_squared(v, np.array([bn, bt1, bt2]))
    vA2 = b2 / (b2 + rho_h)
    a2 = cs2 + vA2 * (1.0 - cs2)
    v2 = v @ v
    root = np.sqrt(a2 * (1.0 - v2) * (1.0 - v2 * a2 - vn * vn * (1.0 - a2)))
    return np.array(
        [
            (vn * (1.0 - a2) - root) / (1.0 - v2 * a2),
            (vn * (1.0 - a2) + root) / (1.0 - v2 * a2),
        ]
    )


def outer_speeds(left, right, bn):
    """lam_L = min of the two lam-, lam_R = max of the two lam+."""
    bl, br = fast_speed_bounds(left, bn), fast_speed_bounds(right, bn)
    return min(bl[0], br[0]), max(bl[1], br[1])


# ---------------------------------------------------------------- HLL
def hll_state(left, right, bn, lam_l, lam_r):
    UL, FL, _ = state_and_flux(left, bn)
    UR, FR, _ = state_and_flux(right, bn)
    return (lam_r * UR - lam_l * UL + FL - FR) / (lam_r - lam_l)


def hll_flux(left, right, bn, lam_l, lam_r):
    UL, FL, _ = state_and_flux(left, bn)
    UR, FR, _ = state_and_flux(right, bn)
    return (lam_r * FL - lam_l * FR + lam_l * lam_r * (UR - UL)) / (
        lam_r - lam_l
    )


def hll_ray_flux(left, right, bn, lam_l, lam_r, w):
    if w <= lam_l:
        U, F, _ = state_and_flux(left, bn)
        return F - w * U
    if w >= lam_r:
        U, F, _ = state_and_flux(right, bn)
        return F - w * U
    return hll_flux(left, right, bn, lam_l, lam_r) - w * hll_state(
        left, right, bn, lam_l, lam_r
    )


def con2prim_ideal(U, bn, gamma):
    """Every physical ideal-gas primitive state whose state vector (tau form)
    is U.

    With Z = rho h W^2: v = (S + (S.B) B/Z)/(Z + B^2) and
    v^2(Z) = (S^2 Z^2 + (S.B)^2 (2 Z + B^2))/(Z^2 (Z + B^2)^2).  With y = 1/W
    the energy E = Z + B^2 - p_T is linear in y once y^2 = 1 - v^2(Z), so
    y = y(Z), and y(Z)^2 = 1 - v^2(Z) is a polynomial in Z of degree 10.  All
    its roots are taken, polished by Newton on y(Z)^2 - 1 + v^2(Z), and kept
    if Z > 0, 0 < y <= 1, p > 0.  Returns a list of dicts (rho, p, v, pT)."""
    D, S, tau, Bt = U[0], np.asarray(U[1:4]), U[4], np.asarray(U[5:7])
    E = tau + D
    B = np.array([bn, Bt[0], Bt[1]])
    BB = B @ B
    SB = S @ B
    SS = S @ S
    g1 = (gamma - 1.0) / gamma
    P = np.polynomial.polynomial
    z = np.array([0.0, 1.0])
    zpb = np.array([BB, 1.0])
    den = P.polymul(P.polymul(z, z), P.polymul(zpb, zpb))  # Z^2 (Z+B^2)^2
    num_y2 = P.polysub(
        den, P.polyadd(SS * P.polymul(z, z), SB * SB * np.array([BB, 2.0]))
    )
    # c0 * Z^2 (Z+B^2)^2 = (E - Z - B^2) den + g1 Z num_y2 + (B^2 num_y2 + SB^2
    # (Z+B^2)^2)/2
    c0n = P.polyadd(
        P.polyadd(
            P.polymul(np.array([E - BB, -1.0]), den), g1 * P.polymul(z, num_y2)
        ),
        0.5 * P.polyadd(BB * num_y2, SB * SB * P.polymul(zpb, zpb)),
    )
    c1 = -g1 * D
    # y = -c0/c1:  c0n^2 = c1^2 den num_y2
    poly = P.polysub(P.polymul(c0n, c0n), c1 * c1 * P.polymul(den, num_y2))
    out = []

    def residual(Z):
        v2 = (SS * Z * Z + SB * SB * (2.0 * Z + BB)) / (Z * Z * (Z + BB) ** 2)
        c0 = (
            E
            - Z
            - BB
            + g1 * Z * (1.0 - v2)
            + 0.5 * (BB * (1.0 - v2) + SB * SB / (Z * Z))
        )
        return (c0 / c1) ** 2 - (1.0 - v2)

    for r in P.polyroots(poly):
        if abs(r.imag) > 1e-6 * (1.0 + abs(r.real)) or r.real <= 0.0:
            continue
        Z = r.real
        for _ in range(8):  # polish
            h = 1e-7 * Z
            d = (residual(Z + h) - residual(Z - h)) / (2.0 * h)
            if d == 0.0:
                break
            Z = Z - residual(Z) / d
        v2 = (SS * Z * Z + SB * SB * (2.0 * Z + BB)) / (Z * Z * (Z + BB) ** 2)
        c0 = (
            E
            - Z
            - BB
            + g1 * Z * (1.0 - v2)
            + 0.5 * (BB * (1.0 - v2) + SB * SB / (Z * Z))
        )
        y = -c0 / c1
        if not (0.0 < y <= 1.0):
            continue
        rho = D * y
        pg = g1 * (Z * y * y - D * y)
        if pg <= 0.0 or rho <= 0.0:
            continue
        v = (S + SB * B / Z) / (Z + BB)
        b2 = BB * y * y + (SB / Z) ** 2
        if any(abs(Z - o["Z"]) < 1e-10 * Z for o in out):
            continue
        out.append({"rho": rho, "p": pg, "v": v, "pT": pg + 0.5 * b2, "Z": Z})
    return out


def hll_seed_pressure(left, right, bn, lam_l, lam_r, gamma):
    """MUB09 eq. 53's p^hll (the total pressure of the ideal-gas state whose U
    is the HLL state; None unless unique) and the larger real root of eq. 55
    (None if complex).
    """
    Uh = hll_state(left, right, bn, lam_l, lam_r)
    Fh = hll_flux(left, right, bn, lam_l, lam_r)
    sols = con2prim_ideal(Uh, bn, gamma)
    E_h, m_h = Uh[TAU] + Uh[0], Uh[1]
    FE_h, Fm_h = Fh[TAU] + Fh[0], Fh[1]
    b = E_h - Fm_h
    c = m_h * FE_h - Fm_h * E_h
    disc = b * b - 4.0 * c
    p_quad = None if disc < 0.0 else 0.5 * (-b + np.sqrt(disc))
    return {
        "p_hll": sols[0]["pT"] if len(sols) == 1 else None,
        "p_hll_all": [s["pT"] for s in sols],
        "p_quad": p_quad,
    }


# ---------------------------------------------------------------- HLLD
def fast_jump_state(R, lam, bn, p):
    """MUB09 sec. 3.1: the state behind a front of speed lam from R = lam U - F
    (E form) of the state ahead and the total pressure p behind it.

    Eqs. 23-25 with A, G, C, Q, X (eqs. 26-30), eq. 21 for B^t, eq. 31 for w,
    eq. 32 for D.  Returns MUB09's eight unknowns.  Nothing here uses that the
    front is fast: ``hllx_fan`` uses the same map for its slow fronts.
    """
    RD, Rmx, Rmy, Rmz, RE, RBy, RBz = R
    A = Rmx - lam * RE + p * (1.0 - lam * lam)
    G = RBy * RBy + RBz * RBz
    C = Rmy * RBy + Rmz * RBz
    Q = -A - G + bn * bn * (1.0 - lam * lam)
    X = bn * (A * lam * bn + C) - (A + G) * (lam * p + RE)
    vx = (bn * (A * bn + lam * C) - (A + G) * (p + Rmx)) / X
    vy = (Q * Rmy + RBy * (C + bn * (lam * Rmx - RE))) / X
    vz = (Q * Rmz + RBz * (C + bn * (lam * Rmx - RE))) / X
    By = (RBy - bn * vy) / (lam - vx)
    Bz = (RBz - bn * vz) / (lam - vx)
    w = p + (RE - (vx * Rmx + vy * Rmy + vz * Rmz)) / (lam - vx)
    D = RD / (lam - vx)
    return np.array([D, vx, vy, vz, By, Bz, w, p])


def k_vector(R, lam, bn, p, eta_):
    """MUB09 eq. 43: K = (R_m + p e_x + R_B eta)/(lam p + R_E + B^x eta),
    R_{B^x} = lam B^x."""
    RB = np.array([lam * bn, R[5], R[6]])
    return (R[1:4] + p * E_X + RB * eta_) / (lam * p + R[4] + bn * eta_)


def k_vector_of_state(X, bn, eta_):
    """MUB09 eq. 36: K = v + B/(W sigma^0), W sigma^0 = W^2 (eta + v.B)."""
    v = X[1:4]
    B = np.array([bn, X[4], X[5]])
    return v + B * (1.0 - v @ v) / (eta_ + v @ B)


def rotational_velocity(K, eta_, Bt, bn):
    """MUB09 eq. 47: v = K - B (1 - K^2)/(eta - K.B)."""
    B = np.array([bn, Bt[0], Bt[1]])
    return K - B * (1.0 - K @ K) / (eta_ - K @ B)


def hlld_fan(left, right, bn, lam_l, lam_r, p):
    """The five-wave fan of MUB09 at the trial total pressure p (a root or not).

    Regions L, aL, cL, cR, aR, R; waves lam_l, lam_aL = K^x_L, lam_c,
    lam_aR = K^x_R, lam_r.  lam_c is the mean of v^x_cL and v^x_cR (equal at a
    root).  f = v^x_cL - v^x_cR (MUB09's eq. 48 is -f).  U and F of every
    region are in the tau form."""
    UL, FL, _ = state_and_flux(left, bn)
    UR, FR, _ = state_and_flux(right, bn)
    R_L = lam_l * tau_to_e(UL) - tau_to_e(FL)  # eq. 12
    R_R = lam_r * tau_to_e(UR) - tau_to_e(FR)
    X_aL = fast_jump_state(R_L, lam_l, bn, p)
    X_aR = fast_jump_state(R_R, lam_r, bn, p)
    w_L, w_R = X_aL[6], X_aR[6]
    out = {
        "p": p,
        "X_aL": X_aL,
        "X_aR": X_aR,
        "w_L": w_L,
        "w_R": w_R,
        "U_L": UL,
        "F_L": FL,
        "U_R": UR,
        "F_R": FR,
        "lam_l": lam_l,
        "lam_r": lam_r,
    }
    if not (w_L > 0.0 and w_R > 0.0):
        out["failed"] = "w <= 0 behind a fast wave: eta = sqrt(w) undefined"
        return out
    U_aL, F_aL = aux_state(X_aL, bn), aux_flux(X_aL, bn)
    U_aR, F_aR = aux_state(X_aR, bn), aux_flux(X_aR, bn)
    eta_L, eta_R = eta("L", bn, w_L), eta("R", bn, w_R)  # eq. 35
    K_L = k_vector(R_L, lam_l, bn, p, eta_L)  # eq. 43
    K_R = k_vector(R_R, lam_r, bn, p, eta_R)
    lam_aL, lam_aR = K_L[0], K_R[0]
    delta_K = lam_aR - lam_aL
    # eq. 45: [B^k (lam - v^x) + B^x v^k] of each a region, at its own lam_a
    phi_L = (lam_aL * U_aL - F_aL)[5:7]
    phi_R = (lam_aR * U_aR - F_aR)[5:7]
    Bc_hat = phi_R - phi_L
    out.update(
        {
            "U_aL": e_to_tau(U_aL),
            "F_aL": e_to_tau(F_aL),
            "U_aR": e_to_tau(U_aR),
            "F_aR": e_to_tau(F_aR),
            "eta_L": eta_L,
            "eta_R": eta_R,
            "K_L": K_L,
            "K_R": K_R,
            "lam_aL": lam_aL,
            "lam_aR": lam_aR,
            "delta_K": delta_K,
            "Bc_hat": Bc_hat,
        }
    )
    degenerate = (bn == 0.0) or (delta_K == 0.0)
    out["degenerate"] = degenerate
    if degenerate:
        # B^n = 0: eq. 47 gives v^x_c = K^x, so f = K^x_L - K^x_R; the c regions
        # have zero width
        out.update(
            {
                "f": lam_aL - lam_aR if bn == 0.0 else np.nan,
                "lam_c": 0.5 * (lam_aL + lam_aR),
            }
        )
    else:
        B_c = Bc_hat / delta_K
        v_cL = rotational_velocity(K_L, eta_L, B_c, bn)  # eq. 47
        v_cR = rotational_velocity(K_R, eta_R, B_c, bn)
        D_cL = X_aL[0] * (lam_aL - X_aL[1]) / (lam_aL - v_cL[0])  # eq. 50
        D_cR = X_aR[0] * (lam_aR - X_aR[1]) / (lam_aR - v_cR[0])
        X_cL = np.concatenate([[D_cL], v_cL, B_c, [w_L, p]])
        X_cR = np.concatenate([[D_cR], v_cR, B_c, [w_R, p]])
        out.update(
            {
                "B_c": B_c,
                "v_cL": v_cL,
                "v_cR": v_cR,
                "X_cL": X_cL,
                "X_cR": X_cR,
                "U_cL": e_to_tau(aux_state(X_cL, bn)),
                "F_cL": e_to_tau(aux_flux(X_cL, bn)),
                "U_cR": e_to_tau(aux_state(X_cR, bn)),
                "F_cR": e_to_tau(aux_flux(X_cR, bn)),
                "f": v_cL[0] - v_cR[0],
                "lam_c": 0.5 * (v_cL[0] + v_cR[0]),
            }
        )
    lam_c = out["lam_c"]
    b2_aL = b_squared(X_aL[1:4], np.array([bn, X_aL[4], X_aL[5]]))
    b2_aR = b_squared(X_aR[1:4], np.array([bn, X_aR[4], X_aR[5]]))
    out["admissibility"] = {  # eq. 54, fast states
        "eq54 wL > p": bool(w_L > p),
        "eq54 wR > p": bool(w_R > p),
        "eq54 vx_aL > lamL": bool(X_aL[1] > lam_l),
        "eq54 vx_aR < lamR": bool(X_aR[1] < lam_r),
        # degenerate at B^n = 0 (left out); fails at Delta K = 0 with B^n != 0
        # (B_c infinite)
        "eq54 vx_cL > lamAL": (
            None
            if bn == 0.0
            else (False if degenerate else bool(out["v_cL"][0] > lam_aL))
        ),
        "eq54 vx_cR < lamAR": (
            None
            if bn == 0.0
            else (False if degenerate else bool(out["v_cR"][0] < lam_aR))
        ),
        "aL |v| < 1": bool(X_aL[1:4] @ X_aL[1:4] < 1.0),
        "aR |v| < 1": bool(X_aR[1:4] @ X_aR[1:4] < 1.0),
        "aL D > 0": bool(X_aL[0] > 0.0),
        "aR D > 0": bool(X_aR[0] > 0.0),
        "aL p - b2/2 > 0": bool(p - 0.5 * b2_aL > 0.0),
        "aR p - b2/2 > 0": bool(p - 0.5 * b2_aR > 0.0),
    }
    out["order"] = {
        "lamL < lamAL": bool(lam_l < lam_aL),
        "lamAL < lamC": bool(lam_aL < lam_c),
        "lamC < lamAR": bool(lam_c < lam_aR),
        "lamAR < lamR": bool(lam_aR < lam_r),
    }
    out["admissible"] = all(
        v for v in out["admissibility"].values() if v is not None
    )
    out["speeds"] = np.array([lam_l, lam_aL, lam_c, lam_aR, lam_r])
    return out


def hlld_ray_flux_from_fan(fan, w):
    """F - w U on the ray w: split at lam_c, then on each side the outermost
    wave first (at lam_c exactly the left chain is used; the two agree at a
    root)."""
    if w <= fan["lam_l"]:
        return fan["F_L"] - w * fan["U_L"]
    if w >= fan["lam_r"]:
        return fan["F_R"] - w * fan["U_R"]
    if w <= fan["lam_c"]:
        if w <= fan["lam_aL"] or fan["degenerate"]:
            return fan["F_aL"] - w * fan["U_aL"]
        return fan["F_cL"] - w * fan["U_cL"]
    if w >= fan["lam_aR"] or fan["degenerate"]:
        return fan["F_aR"] - w * fan["U_aR"]
    return fan["F_cR"] - w * fan["U_cR"]


def hlld_ray_flux(left, right, bn, lam_l, lam_r, p, w):
    fan = hlld_fan(left, right, bn, lam_l, lam_r, p)
    if "failed" in fan:
        raise ValueError(fan["failed"])
    return hlld_ray_flux_from_fan(fan, w)


# ---------------------------------------------------------------- HLLx
def hllx_fan(left, right, bn, lam_l, lam_r, lam_sl, lam_sr, gamma, z):
    """The seven-wave fan at the trial unknowns
    z = (p_fL, p_fR, p_m, B^t1_aL, B^t2_aL, B^t1_aR, B^t2_aR): the total
    pressures behind the two fast fronts and between the slow fronts, and the
    transverse fields between each rotational and slow front.

    On each side: the state behind the fast front from MUB09's jump map at
    p_f; the rotational front moves at K^x (eq. 43) and carries K, w and p_f,
    the velocity behind it is eq. 47 with the trial field, and D follows from
    the mass jump; the slow front is the same jump map from the state behind
    the rotational front to p_m at the given slow speed.

    residual = (v_sL - v_sR [3], B^t_sL - B^t_sR [2], C_EOS(X_sL),
    C_EOS(X_sR)), not normalized (the last two are energy densities);
    residual_scaled divides the field jumps by sqrt(w_bar) and the C_EOS by
    w_bar, w_bar = (w_T,L + w_T,R)/2 of the input states.  lam_c is the mean
    of v^x_sL and v^x_sR.  U and F of every region in the tau form.
    """
    z = np.asarray(z, dtype=float)
    UL, FL, _ = state_and_flux(left, bn)
    UR, FR, _ = state_and_flux(right, bn)
    R_L = lam_l * tau_to_e(UL) - tau_to_e(FL)
    R_R = lam_r * tau_to_e(UR) - tau_to_e(FR)
    p_fL, p_fR, p_m = z[0], z[1], z[2]
    Bt_aL, Bt_aR = z[3:5], z[5:7]
    X_fL = fast_jump_state(R_L, lam_l, bn, p_fL)
    X_fR = fast_jump_state(R_R, lam_r, bn, p_fR)
    out = {
        "z": z,
        "X_fL": X_fL,
        "X_fR": X_fR,
        "U_L": UL,
        "F_L": FL,
        "U_R": UR,
        "F_R": FR,
        "lam_l": lam_l,
        "lam_r": lam_r,
        "lam_sl": lam_sl,
        "lam_sr": lam_sr,
    }
    if not (X_fL[6] > 0.0 and X_fR[6] > 0.0):
        out["failed"] = "w <= 0 behind a fast front: eta = sqrt(w) undefined"
        return out
    if bn == 0.0:
        out["failed"] = (
            "B^n = 0: the rotational fronts coincide with the contact"
        )
        return out
    eta_L, eta_R = eta("L", bn, X_fL[6]), eta("R", bn, X_fR[6])
    K_L = k_vector(R_L, lam_l, bn, p_fL, eta_L)
    K_R = k_vector(R_R, lam_r, bn, p_fR, eta_R)
    lam_aL, lam_aR = K_L[0], K_R[0]
    v_aL = rotational_velocity(K_L, eta_L, Bt_aL, bn)
    v_aR = rotational_velocity(K_R, eta_R, Bt_aR, bn)
    D_aL = X_fL[0] * (lam_aL - X_fL[1]) / (lam_aL - v_aL[0])
    D_aR = X_fR[0] * (lam_aR - X_fR[1]) / (lam_aR - v_aR[0])
    X_aL = np.concatenate([[D_aL], v_aL, Bt_aL, [X_fL[6], p_fL]])
    X_aR = np.concatenate([[D_aR], v_aR, Bt_aR, [X_fR[6], p_fR]])
    R_sL = lam_sl * aux_state(X_aL, bn) - aux_flux(X_aL, bn)
    R_sR = lam_sr * aux_state(X_aR, bn) - aux_flux(X_aR, bn)
    X_sL = fast_jump_state(R_sL, lam_sl, bn, p_m)
    X_sR = fast_jump_state(R_sR, lam_sr, bn, p_m)
    if not (X_sL[1:4] @ X_sL[1:4] < 1.0 and X_sR[1:4] @ X_sR[1:4] < 1.0):
        # C_EOS contains sqrt(1 - v^2): a superluminal central state has no real
        # closure residual
        out["failed"] = (
            "a state behind a slow front is superluminal: C_EOS is not real"
        )
        return out
    residual = np.concatenate(
        [
            X_sL[1:4] - X_sR[1:4],
            X_sL[4:6] - X_sR[4:6],
            [c_eos_ideal(X_sL, bn, gamma), c_eos_ideal(X_sR, bn, gamma)],
        ]
    )
    w_bar = 0.5 * (prim_to_aux(left, bn)[6] + prim_to_aux(right, bn)[6])
    lam_c = 0.5 * (X_sL[1] + X_sR[1])
    out.update(
        {
            "residual": residual,
            "residual_scaled": np.concatenate(
                [
                    residual[0:3],
                    residual[3:5] / np.sqrt(w_bar),
                    residual[5:7] / w_bar,
                ]
            ),
            "w_bar": w_bar,
            "K_L": K_L,
            "K_R": K_R,
            "eta_L": eta_L,
            "eta_R": eta_R,
            "lam_aL": lam_aL,
            "lam_aR": lam_aR,
            "lam_c": lam_c,
            "speeds": np.array(
                [lam_l, lam_aL, lam_sl, lam_c, lam_sr, lam_aR, lam_r]
            ),
            "X_aL": X_aL,
            "X_aR": X_aR,
            "X_sL": X_sL,
            "X_sR": X_sR,
        }
    )
    for name, X in (
        ("fL", X_fL),
        ("aL", X_aL),
        ("sL", X_sL),
        ("sR", X_sR),
        ("aR", X_aR),
        ("fR", X_fR),
    ):
        out["U_" + name] = e_to_tau(aux_state(X, bn))
        out["F_" + name] = e_to_tau(aux_flux(X, bn))
    s = out["speeds"]
    adm = {
        "lamL < lamAL": bool(s[0] < s[1]),
        "lamAL < lamSL": bool(s[1] < s[2]),
        "lamSL < lamC": bool(s[2] < s[3]),
        "lamC < lamSR": bool(s[3] < s[4]),
        "lamSR < lamAR": bool(s[4] < s[5]),
        "lamAR < lamR": bool(s[5] < s[6]),
    }
    for name, X in (
        ("fL", X_fL),
        ("aL", X_aL),
        ("sL", X_sL),
        ("sR", X_sR),
        ("aR", X_aR),
        ("fR", X_fR),
    ):
        b2 = b_squared(X[1:4], np.array([bn, X[4], X[5]]))
        adm[name + " |v| < 1"] = bool(X[1:4] @ X[1:4] < 1.0)
        adm[name + " D > 0"] = bool(X[0] > 0.0)
        adm[name + " p - b2/2 > 0"] = bool(X[7] - 0.5 * b2 > 0.0)
        adm[name + " w - b2 > 0"] = bool(X[6] - b2 > 0.0)
    adm["fL w > p"] = bool(X_fL[6] > p_fL)
    adm["fR w > p"] = bool(X_fR[6] > p_fR)
    out["admissibility"] = adm
    out["admissible"] = all(adm.values())
    return out


def hllx_ray_flux_from_fan(fan, w):
    """F - w U on the ray w: split at lam_c, then on each side the outermost
    wave first."""
    s = fan["speeds"]
    if w <= s[3]:
        if w <= s[0]:
            return fan["F_L"] - w * fan["U_L"]
        if w <= s[1]:
            return fan["F_fL"] - w * fan["U_fL"]
        if w <= s[2]:
            return fan["F_aL"] - w * fan["U_aL"]
        return fan["F_sL"] - w * fan["U_sL"]
    if w >= s[6]:
        return fan["F_R"] - w * fan["U_R"]
    if w >= s[5]:
        return fan["F_fR"] - w * fan["U_fR"]
    if w >= s[4]:
        return fan["F_aR"] - w * fan["U_aR"]
    return fan["F_sR"] - w * fan["U_sR"]


def hllx_ray_flux(left, right, bn, lam_l, lam_r, lam_sl, lam_sr, gamma, z, w):
    fan = hllx_fan(left, right, bn, lam_l, lam_r, lam_sl, lam_sr, gamma, z)
    if "failed" in fan:
        raise ValueError(fan["failed"])
    return hllx_ray_flux_from_fan(fan, w)


def hllx_seed(hlld_fan_at_root):
    """The seed z0 = (p*, p*, p*, B_c, B_c) of the HLLx unknowns from an HLLD
    fan at its root: its total pressure and the field between its rotational
    waves."""
    f = hlld_fan_at_root
    return np.concatenate([[f["p"], f["p"], f["p"]], f["B_c"], f["B_c"]])


# ------------------------------------------------------- field-aligned branch
# The branch is taken where the transverse field and velocity are small, not
# only zero, and the star region's relation carries the term Delta that
# hydrodynamics lacks. Delta* comes from the HLL state and flux of B^t between
# the outer speeds.
def hydro_state_flux(prim, bn):
    """q = (D, S_n, E') with E' = E - bn^2/2, and its flux
    (F_D, F(S_n) + bn^2/2, F_E), from the full state (any B^t and v_t).  With
    B^t = 0 and v_t = 0 they are exactly those of relativistic hydrodynamics."""
    X = prim_to_aux(prim, bn)
    U, F = aux_state(X, bn), aux_flux(X, bn)
    return (
        np.array([U[0], U[1], U[TAU] - 0.5 * bn * bn]),
        np.array([F[0], F[1] + 0.5 * bn * bn, F[TAU]]),
    )


def field_aligned_delta(prim, bn):
    """Delta = (E' + p') v_n - S_n of a state, with
    p' = F(S_n) + bn^2/2 - S_n v_n, in its closed form

        Delta = bn^2 v_n |v_t|^2 + bn (1 - v_n^2) (v_t . B^t)

    (derived symbolically): no term in |B^t|^2, and exactly 0 where
    v_t = 0."""
    vn, vt1, vt2, bt1, bt2 = prim[4], prim[5], prim[6], prim[7], prim[8]
    return bn * bn * vn * (vt1 * vt1 + vt2 * vt2) + bn * (1.0 - vn * vn) * (
        vt1 * bt1 + vt2 * bt2
    )


def field_aligned_parts(left, right, bn, lam_l, lam_r, lam_sl, lam_sr):
    """The three-wave fan of the field-aligned branch for
    q = (D, S_n, E'), between the slow speeds lam_sl and lam_sr, derived from
    the jump conditions (MB05's HLLC when Delta* = 0).

    In each star region F_D = D* lam*, F_E = S*, F_m = S* lam* + p*, and
    S* = (E'* + p*) lam* - Delta*, with one p* and one Delta* for both sides.
    Delta* is the Delta of a state (``field_aligned_delta``, which is also
    Delta = (v_n B^t - F_B).(B^t - v_n F_B), F_B = F(B^t)) with v_n = lam and
    B^t, F_B replaced by B, F, the HLL state and flux of B^t between the outer
    speeds:

        Delta*(lam) = (lam B - F).(B - lam F) = c0 + c1 lam + c2 lam^2,
        c0 = c2 = -F.B,  c1 = |B|^2 + |F|^2,

    used at lam = lam*.  With R = lam_s q - Fq of the side s, the jump
    conditions give

        p*_s = (R_m - R_E lam* + lam_s Delta*)/(lam_s lam* - 1),
        D* = R_D/(lam_s - lam*),  S* = (R_m + p*)/(lam_s - lam*),
        E'* = (R_E + p* lam* - Delta*)/(lam_s - lam*),

    and p*_L = p*_R is the quadratic

        (F_E^hll + c2) lam^2 - (E'^hll + F_m^hll - c1) lam
            + (S_n^hll + c0) = 0

    with the HLL state and flux between the slow speeds; its root with
    |lam| < 1 is 2 m/(a + sqrt(a^2 - 4 A m)), A = F_E^hll + c2,
    a = E'^hll + F_m^hll - c1, m = S_n^hll + c0.  The contact pressure is the
    mean of the two sides' p*_s.  Identical states and isolated contacts are
    exact; where B^t = v_t = 0 on both sides c0 = c1 = c2 = 0 and this is
    MB05's HLLC, bit for bit.  "delta_L", "delta_R" are the two states' own
    Delta (closed form), "delta_star" is Delta*(lam*) and "delta_star_coeffs"
    is (c0, c1, c2).  The returned "U_hll", "F_hll" are the HLL state and flux
    of all seven components between the outer speeds."""
    qL, FqL = hydro_state_flux(left, bn)
    qR, FqR = hydro_state_flux(right, bn)
    UL, FL, _ = state_and_flux(left, bn)
    UR, FR, _ = state_and_flux(right, bn)
    U_hll = (lam_r * UR - lam_l * UL + FL - FR) / (lam_r - lam_l)
    F_hll = (lam_r * FL - lam_l * FR + lam_l * lam_r * (UR - UL)) / (
        lam_r - lam_l
    )
    # the HLL state and flux of B^t between the outer speeds
    B, F = U_hll[5:7], F_hll[5:7]
    FB = F @ B
    # Delta*(lam) = c0 + c1 lam + c2 lam^2
    coeffs = np.array([-FB, B @ B + F @ F, -FB])
    delta_L = field_aligned_delta(left, bn)
    delta_R = field_aligned_delta(right, bn)
    q_hll = (lam_sr * qR - lam_sl * qL + FqL - FqR) / (lam_sr - lam_sl)
    Fq_hll = (lam_sr * FqL - lam_sl * FqR + lam_sl * lam_sr * (qR - qL)) / (
        lam_sr - lam_sl
    )
    # with c = 0 each of a, A, m is the number without Delta*, bit for bit
    a = (q_hll[2] + Fq_hll[1]) - coeffs[1]
    A = Fq_hll[2] + coeffs[2]
    m = q_hll[1] + coeffs[0]
    disc = a * a - 4.0 * A * m
    if not disc >= 0.0:
        # no real contact speed (none found inside the branch's conditions)
        return None
    lam_star = 2.0 * m / (a + np.sqrt(disc))
    delta_star = (
        coeffs[0] + coeffs[1] * lam_star + coeffs[2] * lam_star * lam_star
    )
    R_L = lam_sl * qL - FqL
    R_R = lam_sr * qR - FqR
    # written as (lam* R_E - R_m - lam_s Delta*)/(1 - lam_s lam*): with
    # Delta* = 0 it is the form without Delta*, bit for bit
    p_sL = (lam_star * R_L[2] - R_L[1] - lam_sl * delta_star) / (
        1.0 - lam_sl * lam_star
    )
    p_sR = (lam_star * R_R[2] - R_R[1] - lam_sr * delta_star) / (
        1.0 - lam_sr * lam_star
    )
    p_s = 0.5 * (p_sL + p_sR)
    q_sL = np.array(
        [R_L[0], R_L[1] + p_s, R_L[2] + p_s * lam_star - delta_star]
    ) / (lam_sl - lam_star)
    q_sR = np.array(
        [R_R[0], R_R[1] + p_s, R_R[2] + p_s * lam_star - delta_star]
    ) / (lam_sr - lam_star)
    return {
        "qL": qL,
        "FqL": FqL,
        "qR": qR,
        "FqR": FqR,
        "q_hll": q_hll,
        "Fq_hll": Fq_hll,
        "lam_star": lam_star,
        "p_starL": p_sL,
        "p_starR": p_sR,
        "p_star": p_s,
        "q_starL": q_sL,
        "q_starR": q_sR,
        "Fq_starL": FqL + lam_sl * (q_sL - qL),
        "Fq_starR": FqR + lam_sr * (q_sR - qR),
        "U_L": UL,
        "F_L": FL,
        "U_R": UR,
        "F_R": FR,
        "U_hll": U_hll,
        "F_hll": F_hll,
        "delta_L": delta_L,
        "delta_R": delta_R,
        "delta_star": delta_star,
        "delta_star_coeffs": coeffs,
    }


def field_aligned_ray_flux(left, right, bn, lam_l, lam_r, lam_sl, lam_sr, w):
    """F - w U on the ray w for the field-aligned branch:
    (D, S_n, tau) from the three-wave fan of field_aligned_parts between the
    slow speeds, (S_t1, S_t2, B^t1, B^t2) from HLL between the outer speeds."""
    fa = field_aligned_parts(left, right, bn, lam_l, lam_r, lam_sl, lam_sr)
    if fa is None:
        return None  # no real contact speed
    half_bn2 = 0.5 * bn * bn
    if w <= lam_sl:
        q, Fq = fa["qL"], fa["FqL"]
    elif w >= lam_sr:
        q, Fq = fa["qR"], fa["FqR"]
    elif w <= fa["lam_star"]:
        q, Fq = fa["q_starL"], fa["Fq_starL"]
    else:
        q, Fq = fa["q_starR"], fa["Fq_starR"]
    if w <= lam_l:
        tr = fa["F_L"] - w * fa["U_L"]
    elif w >= lam_r:
        tr = fa["F_R"] - w * fa["U_R"]
    else:
        tr = fa["F_hll"] - w * fa["U_hll"]
    # back to the MHD slots: F(S_n) = Fq_m - bn^2/2;  tau = (E - bn^2/2) +
    # bn^2/2 - D
    return np.array(
        [
            Fq[0] - w * q[0],
            (Fq[1] - half_bn2) - w * q[1],
            tr[2],
            tr[3],
            (Fq[2] - Fq[0]) - w * (q[2] + half_bn2 - q[0]),
            tr[5],
            tr[6],
        ]
    )
