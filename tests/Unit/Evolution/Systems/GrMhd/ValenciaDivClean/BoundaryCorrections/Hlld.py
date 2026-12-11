# Distributed under the MIT License.
# See LICENSE.txt for details.

import numpy as np

_light_speed_density_cutoff = 1.0e-8
_magnetic_field_magnitude_for_hydro = 1.0e-30
# The equation of state of the test: an ideal gas with this adiabatic index
_adiabatic_index = 5.0 / 3.0

# The constants of the secant iteration, as in HlldKernel.hpp
_quadratic_seed_threshold = 0.01
_seed_residual_tolerance = 1.0e-12
_first_trial_factor = 1.025
_retry_trial_factor = 1.0 + 1.0e-4
_pressure_step_tolerance = 1.0e-5
_residual_tolerance = 1.0e-6
_root_residual_tolerance = 1.0e-12
_max_trial_pressures = 15
_trials_before_growth_test = 4
_negative_pressure_replacement = 1.0e-6
_rotational_speed_difference_offset = 1.0e-12
_wave_order_slack = 1.0e-6


# The special-relativistic system in an orthonormal frame
# (SpecialRelativisticMhd.hpp). A state is the tuple
# (rho, epsilon, p, c_s^2, v[3], B_t[2]); the normal field b_n is passed
# beside it. State vectors are (D, S_n, S_t1, S_t2, tau, B_t1, B_t2).


def _state_and_flux(state, b_n):
    rho, epsilon, pressure, _, v, b_t = state
    b = np.array([b_n, b_t[0], b_t[1]])
    v_squared = np.dot(v, v)
    b_squared = np.dot(b, b)
    b_dot_v = np.dot(b, v)
    lorentz_factor_squared = 1.0 / (1.0 - v_squared)
    lorentz_factor = np.sqrt(lorentz_factor_squared)
    comoving_b_squared = b_squared * (1.0 - v_squared) + b_dot_v**2
    total_pressure = pressure + 0.5 * comoving_b_squared
    enthalpy_density = rho * (1.0 + epsilon) + pressure
    density = rho * lorentz_factor
    momentum = (
        enthalpy_density * lorentz_factor_squared + b_squared
    ) * v - b_dot_v * b
    tau = (
        enthalpy_density * lorentz_factor_squared
        - density
        - total_pressure
        + b_squared
    )
    u = np.array(
        [density, momentum[0], momentum[1], momentum[2], tau, b[1], b[2]]
    )
    momentum_flux = momentum * v[0] - b[0] * (
        b * (1.0 - v_squared) + b_dot_v * v
    )
    momentum_flux[0] += total_pressure
    f = np.array(
        [
            density * v[0],
            momentum_flux[0],
            momentum_flux[1],
            momentum_flux[2],
            momentum[0] - density * v[0],
            b[1] * v[0] - b[0] * v[1],
            b[2] * v[0] - b[0] * v[2],
        ]
    )
    return u, f, total_pressure


def _fast_speed_bounds(state, b_n):
    """The bounds of the two fast magnetosonic speeds (left-going,
    right-going): the speeds of a wave that moves with a in the fluid frame,
    a^2 = c_s^2 + v_A^2 (1 - c_s^2), v_A^2 = b^2 / (b^2 + rho h), clamped to
    [-1, 1]. Returns None for a state without them."""
    rho, epsilon, pressure, sound_speed_squared, v, b_t = state
    b = np.array([b_n, b_t[0], b_t[1]])
    v_squared = np.dot(v, v)
    b_squared = np.dot(b, b)
    enthalpy_density = rho * (1.0 + epsilon) + pressure
    if not (
        np.isfinite(v_squared)
        and np.isfinite(b_squared)
        and np.isfinite(enthalpy_density)
        and np.isfinite(sound_speed_squared)
    ):
        return None
    if not (
        v_squared < 1.0
        and enthalpy_density > 0.0
        and 0.0 <= sound_speed_squared <= 1.0
    ):
        return None
    comoving_b_squared = b_squared * (1.0 - v_squared) + np.dot(b, v) ** 2
    alfven_speed_squared = comoving_b_squared / (
        enthalpy_density + comoving_b_squared
    )
    a_squared = sound_speed_squared + alfven_speed_squared * (
        1.0 - sound_speed_squared
    )
    denominator = 1.0 - v_squared * a_squared
    discriminant = max(
        0.0,
        a_squared
        * (1.0 - v_squared)
        * (denominator - v[0] ** 2 * (1.0 - a_squared)),
    )
    center = v[0] * (1.0 - a_squared)
    return np.array(
        [
            max(-1.0, (center - np.sqrt(discriminant)) / denominator),
            min(1.0, (center + np.sqrt(discriminant)) / denominator),
        ]
    )


def _ideal_gas_total_pressure(u, b_n, adiabatic_index):
    density = u[0]
    s = u[1:4]
    tau = u[4]
    b = np.array([b_n, u[5], u[6]])
    s_squared = np.dot(s, s)
    b_squared = np.dot(b, b)
    s_dot_b_squared = np.dot(s, b) ** 2
    if not (
        np.isfinite(density)
        and np.isfinite(tau)
        and np.isfinite(s_squared)
        and np.isfinite(b_squared)
        and density > 0.0
    ):
        return None
    ratio = (adiabatic_index - 1.0) / adiabatic_index
    perpendicular_term = b_squared * s_squared - s_dot_b_squared

    def kinematics(z_minus_density):
        z = z_minus_density + density
        if not z > 0.0:
            return None
        y = 1.0 / (z + b_squared)
        v_squared = (
            s_dot_b_squared / z**2 * y * (y * z + 1.0) + s_squared * y**2
        )
        if not v_squared < 1.0:
            return None
        lorentz_factor = 1.0 / np.sqrt(1.0 - v_squared)
        internal_enthalpy_density = z_minus_density * (
            1.0 - v_squared
        ) - density * v_squared / (lorentz_factor + 1.0)
        return v_squared, lorentz_factor, internal_enthalpy_density, y

    energy = tau + density
    linear = -4.0 * (energy - b_squared)
    constant = s_squared - 2.0 * energy * b_squared + b_squared**2
    z_minus_density = (
        max(
            density,
            (-linear + np.sqrt(max(0.0, linear**2 - 12.0 * constant))) / 6.0,
        )
        - density
    )
    converged = False
    for _ in range(100):
        now = kinematics(z_minus_density)
        if now is None:
            return None
        v_squared, lorentz_factor, internal_enthalpy_density, y = now
        z = z_minus_density + density
        pressure = ratio * internal_enthalpy_density
        residual = (
            z_minus_density
            + 0.5 * (b_squared + perpendicular_term * y**2)
            - (tau + pressure)
        )
        v_squared_derivative = (
            -2.0
            * y**2
            * (
                3.0 * s_dot_b_squared / z**2
                + y * (s_dot_b_squared / z**3 * b_squared**2 + s_squared)
            )
        )
        internal_enthalpy_derivative = (
            1.0
            - v_squared
            - 0.5
            * lorentz_factor
            * (density + 2.0 * internal_enthalpy_density * lorentz_factor)
            * v_squared_derivative
        )
        residual_derivative = (
            1.0
            - ratio * internal_enthalpy_derivative
            - perpendicular_term * y**3
        )
        if residual_derivative == 0.0:
            return None
        step = residual / residual_derivative
        z_minus_density -= step
        if abs(step) <= 1.0e-14 * (z_minus_density + density) or abs(
            residual
        ) <= 4.0 * np.finfo(float).eps * (z + b_squared + abs(tau)):
            converged = True
            break
    now = kinematics(z_minus_density) if converged else None
    if now is None:
        return None
    v_squared, lorentz_factor, internal_enthalpy_density, y = now
    z = z_minus_density + density
    pressure = ratio * internal_enthalpy_density
    if not (pressure > 0.0 and np.isfinite(pressure)):
        return None
    return pressure + 0.5 * (
        b_squared * (1.0 - v_squared) + s_dot_b_squared / z**2
    )


# The five-wave fan (HlldKernel.hpp). The jump vector R = lambda U - F of an
# input state is (R_D, R_m[3], R_E, R_B[2]) with the energy that includes the
# rest mass.


def _jump_vector(u, f, speed):
    r = speed * u - f
    return r[0], r[1:4], r[4] + r[0], r[5:7]


def _fast_wave_state(jump, speed, b_n, p, side_sign):
    """The state behind a fast wave: (v[3], B_t[2], w, eta, K[3]), or None
    where the total enthalpy density is negative."""
    _, r_m, r_e, r_b = jump
    one_minus_speed_squared = 1.0 - speed**2
    a = r_m[0] - speed * r_e + p * one_minus_speed_squared
    g = np.dot(r_b, r_b)
    c = r_m[1] * r_b[0] + r_m[2] * r_b[1]
    q = -a - g + b_n**2 * one_minus_speed_squared
    energy_term = speed * p + r_e
    x = b_n * (a * speed * b_n + c) - (a + g) * energy_term
    transverse_term = c + b_n * (speed * r_m[0] - r_e)
    v = np.array(
        [
            (b_n * (a * b_n + speed * c) - (a + g) * (p + r_m[0])) / x,
            (q * r_m[1] + r_b[0] * transverse_term) / x,
            (q * r_m[2] + r_b[1] * transverse_term) / x,
        ]
    )
    w = p + (r_e - np.dot(v, r_m)) / (speed - v[0])
    if w < 0.0:
        return None
    b_t = -(r_b * energy_term - b_n * r_m[1:3]) / a
    eta = side_sign * (1.0 if b_n > 0.0 else -1.0) * np.sqrt(w)
    denominator = energy_term + b_n * eta
    k = (
        np.array(
            [
                r_m[0] + p + speed * b_n * eta,
                r_m[1] + r_b[0] * eta,
                r_m[2] + r_b[1] * eta,
            ]
        )
        / denominator
    )
    return v, b_t, w, eta, k


def _evaluate_fan(left_jump, right_jump, left_speed, right_speed, b_n, p):
    """The fan at a trial total pressure: a dictionary, with `admissible`
    False and a residual that is not a number where a side has no state."""
    fan = {"total_pressure": p, "residual": np.nan, "admissible": False}
    left = _fast_wave_state(left_jump, left_speed, b_n, p, -1.0)
    right = _fast_wave_state(right_jump, right_speed, b_n, p, 1.0)
    if left is None or right is None:
        return fan
    v_l, b_l, w_l, eta_l, k_l = left
    v_r, b_r, w_r, eta_r, k_r = right
    # one difference of the rotational speeds throughout; the offset only
    # keeps it away from zero
    speed_difference = k_r[0] - k_l[0]
    if speed_difference == 0.0:
        speed_difference = _rotational_speed_difference_offset
    contact_field = np.array(
        [
            b_n * speed_difference,
            (b_r[0] * (k_r[0] - v_r[0]) + b_n * v_r[1])
            - (b_l[0] * (k_l[0] - v_l[0]) + b_n * v_l[1]),
            (b_r[1] * (k_r[0] - v_r[0]) + b_n * v_r[2])
            - (b_l[1] * (k_l[0] - v_l[0]) + b_n * v_l[2]),
        ]
    )

    def normal_velocity(k, eta):
        return k[0] - b_n * (1.0 - np.dot(k, k)) * speed_difference / (
            eta * speed_difference - np.dot(k, contact_field)
        )

    left_velocity = normal_velocity(k_l, eta_l)
    right_velocity = normal_velocity(k_r, eta_r)
    fan.update(
        left=left,
        right=right,
        speed_difference=speed_difference,
        contact_field=contact_field,
        contact_speed=0.5 * (left_velocity + right_velocity),
        residual=left_velocity - right_velocity,
        admissible=bool(
            left_velocity - k_l[0] > -_wave_order_slack
            and k_r[0] - right_velocity > -_wave_order_slack
            and left_speed < v_l[0]
            and right_speed > v_r[0]
            and w_r > p
            and w_l > p
            and k_l[0] - left_speed > -_wave_order_slack
            and right_speed - k_r[0] > -_wave_order_slack
        ),
    )
    return fan


def _seed_pressure(u_hll, f_hll, b_n, left_pressure, right_pressure, gamma):
    """The first guess and whether it is the root of the quadratic."""
    from_quadratic = (
        b_n**2 / max(left_pressure, right_pressure) < _quadratic_seed_threshold
    )
    if not from_quadratic:
        return _ideal_gas_total_pressure(u_hll, b_n, gamma), False
    energy = u_hll[4] + u_hll[0]
    energy_flux = f_hll[4] + f_hll[0]
    linear = energy - f_hll[1]
    constant = u_hll[1] * energy_flux - f_hll[1] * energy
    discriminant = linear**2 - 4.0 * constant
    if not discriminant >= 0.0:
        return None, True
    return 0.5 * (-linear + np.sqrt(discriminant)), True


def _find_root(left_jump, right_jump, left_speed, right_speed, b_n, seed):
    def evaluate(p):
        return _evaluate_fan(
            left_jump, right_jump, left_speed, right_speed, b_n, p
        )

    at_seed = evaluate(seed)
    if np.isnan(at_seed["residual"]) or not at_seed["admissible"]:
        return None
    if abs(at_seed["residual"]) < _seed_residual_tolerance:
        return at_seed
    for first_factor in (_first_trial_factor, _retry_trial_factor):
        previous_pressure = seed
        previous_residual = at_seed["residual"]
        pressure = first_factor * seed
        trial = 0
        stopped = False
        stopped_at_first_trial = False
        while True:
            trial += 1
            fan = evaluate(pressure)
            # the pressure the iteration stopped at is the root if the fan
            # there is admissible and its residual small; else it goes on
            if (
                stopped
                and fan["admissible"]
                and abs(fan["residual"]) < _root_residual_tolerance
            ):
                return fan
            if (
                np.isnan(fan["residual"])
                or not fan["admissible"]
                or trial > _max_trial_pressures
                or (
                    abs(fan["residual"]) > abs(previous_residual)
                    and trial > _trials_before_growth_test
                )
            ):
                break
            step = (
                (pressure - previous_pressure)
                / (fan["residual"] - previous_residual)
                * fan["residual"]
            )
            previous_pressure = pressure
            previous_residual = fan["residual"]
            pressure -= step
            if pressure < 0.0:
                pressure = _negative_pressure_replacement
            stopped = (
                abs(step) < _pressure_step_tolerance * pressure
                or abs(fan["residual"]) < _residual_tolerance
            )
            stopped_at_first_trial = stopped and trial == 1
        # retried only where the attempt failed at its first trial pressure
        # or at the evaluation after a stop there
        if not (trial == 1 or (trial == 2 and stopped_at_first_trial)):
            return None
    return None


def _fast_wave_states_are_physical(
    fan, left_jump, right_jump, left_speed, right_speed, b_n
):
    def is_physical(state, jump, speed):
        v, b_t, _, _, _ = state
        v_squared = np.dot(v, v)
        b_squared = b_n**2 + np.dot(b_t, b_t)
        b_dot_v = b_n * v[0] + np.dot(b_t, v[1:3])
        comoving_b_squared = b_squared * (1.0 - v_squared) + b_dot_v**2
        return (
            v_squared < 1.0
            and fan["total_pressure"] - 0.5 * comoving_b_squared > 0.0
            and jump[0] / (speed - v[0]) > 0.0
        )

    return is_physical(fan["left"], left_jump, left_speed) and is_physical(
        fan["right"], right_jump, right_speed
    )


def _fast_wave_state_vector(state, jump, speed, b_n, p):
    v = state[0]
    r_d, _, r_e, r_b = jump
    density = r_d / (speed - v[0])
    b = np.array(
        [
            b_n,
            (r_b[0] - b_n * v[1]) / (speed - v[0]),
            (r_b[1] - b_n * v[2]) / (speed - v[0]),
        ]
    )
    b_dot_v = np.dot(b, v)
    energy = (r_e + p * v[0] - b_dot_v * b_n) / (speed - v[0])
    momentum = (energy + p) * v - b_dot_v * b
    return np.array(
        [
            density,
            momentum[0],
            momentum[1],
            momentum[2],
            energy - density,
            b[1],
            b[2],
        ]
    )


def _contact_state_vector(fan, fast_wave_vector, b_n, fast):
    p = fan["total_pressure"]
    b = np.array(
        [
            b_n,
            fan["contact_field"][1] / fan["speed_difference"],
            fan["contact_field"][2] / fan["speed_difference"],
        ]
    )

    def velocity(state):
        _, _, _, eta, k = state
        return k - b * (1.0 - np.dot(k, k)) / (eta - np.dot(k, b))

    v = 0.5 * (velocity(fan["left"]) + velocity(fan["right"]))
    rotational_speed = fast[4][0]
    density = (
        fast_wave_vector[0]
        * (rotational_speed - fast[0][0])
        / (rotational_speed - v[0])
    )
    b_dot_v = np.dot(b, v)
    energy = (
        rotational_speed * (fast_wave_vector[4] + fast_wave_vector[0])
        - fast_wave_vector[1]
        + p * v[0]
        - b_dot_v * b[0]
    ) / (rotational_speed - v[0])
    momentum = (energy + p) * v - b_dot_v * b
    return np.array(
        [
            density,
            momentum[0],
            momentum[1],
            momentum[2],
            energy - density,
            b[1],
            b[2],
        ]
    )


def _sample_fan(
    fan, u_left, f_left, u_right, f_right, left_speed, right_speed, b_n, ray
):
    behind_fast_wave = True
    if fan["left"][4][0] >= ray - _wave_order_slack:
        is_left = True
    elif fan["right"][4][0] <= ray + _wave_order_slack:
        is_left = False
    else:
        behind_fast_wave = False
        is_left = fan["contact_speed"] > ray
    u, f, speed, fast = (
        (u_left, f_left, left_speed, fan["left"])
        if is_left
        else (u_right, f_right, right_speed, fan["right"])
    )
    fast_wave_vector = _fast_wave_state_vector(
        fast, _jump_vector(u, f, speed), speed, b_n, fan["total_pressure"]
    )
    if behind_fast_wave:
        return f + speed * (fast_wave_vector - u) - ray * fast_wave_vector
    contact_vector = _contact_state_vector(fan, fast_wave_vector, b_n, fast)
    return (
        f
        + speed * (fast_wave_vector - u)
        + fast[4][0] * (contact_vector - fast_wave_vector)
        - ray * contact_vector
    )


def _hlld_flux(left, right, b_n, gamma, ray):
    u_left, f_left, left_pressure = _state_and_flux(left, b_n)
    u_right, f_right, right_pressure = _state_and_flux(right, b_n)
    left_speed, right_speed = -1.0, 1.0
    left_speeds = _fast_speed_bounds(left, b_n)
    right_speeds = _fast_speed_bounds(right, b_n)
    if left_speeds is not None and right_speeds is not None:
        left_speed = min(left_speeds[0], right_speeds[0])
        right_speed = max(left_speeds[1], right_speeds[1])
    if left_speed >= ray:
        return f_left - ray * u_left
    if right_speed <= ray:
        return f_right - ray * u_right
    width = right_speed - left_speed
    u_hll = (
        right_speed * u_right - left_speed * u_left + f_left - f_right
    ) / width
    f_hll = (
        right_speed * f_left
        - left_speed * f_right
        + left_speed * right_speed * (u_right - u_left)
    ) / width
    seed, _ = _seed_pressure(
        u_hll, f_hll, b_n, left_pressure, right_pressure, gamma
    )
    if seed is not None:
        left_jump = _jump_vector(u_left, f_left, left_speed)
        right_jump = _jump_vector(u_right, f_right, right_speed)
        fan = _find_root(
            left_jump, right_jump, left_speed, right_speed, b_n, seed
        )
        if fan is not None and _fast_wave_states_are_physical(
            fan, left_jump, right_jump, left_speed, right_speed, b_n
        ):
            flux = _sample_fan(
                fan,
                u_left,
                f_left,
                u_right,
                f_right,
                left_speed,
                right_speed,
                b_n,
                ray,
            )
            if np.all(np.isfinite(flux)):
                return flux
    return f_hll - ray * u_hll


def _face_frame(
    lapse_int,
    lapse_ext,
    shift_int,
    shift_ext,
    metric_int,
    metric_ext,
    normal_int,
    normal_ext,
):
    """The frame of the normal observer at a face point (FaceFrame.hpp):
    a dict with the lapse, the face speed, sqrt(gamma), the legs e_(a)^i and
    the duals e^(a)_i (rows), or None where it cannot be built."""
    lapse = 0.5 * (lapse_int + lapse_ext)
    if not (np.isfinite(lapse) and lapse > 0.0):
        return None
    metric = 0.5 * (np.asarray(metric_int) + np.asarray(metric_ext))
    if not np.all(np.isfinite(metric)):
        return None
    determinant = np.linalg.det(metric)
    if not (np.isfinite(determinant) and determinant > 0.0):
        return None
    inverse_metric = np.linalg.inv(metric)
    normal = 0.5 * (np.asarray(normal_int) - np.asarray(normal_ext))
    norm_squared = normal @ inverse_metric @ normal
    if not (np.isfinite(norm_squared) and norm_squared > 0.0):
        return None
    inverse_norm = 1.0 / np.sqrt(norm_squared)
    normal = normal * inverse_norm
    face_speed = 0.5 * (shift_int - shift_ext) * inverse_norm / lapse
    sqrt_det = np.sqrt(determinant)
    legs = np.zeros((3, 3))
    duals = np.zeros((3, 3))
    duals[0] = normal
    legs[0] = inverse_metric @ normal
    axis = 0 if abs(normal[0]) < 0.9 * np.sqrt(metric[0, 0]) else 1
    axis_norm_squared = metric[axis, axis] - normal[axis] ** 2
    if not (np.isfinite(axis_norm_squared) and axis_norm_squared > 0.0):
        return None
    unit_axis = np.zeros(3)
    unit_axis[axis] = 1.0
    legs[1] = (unit_axis - normal[axis] * legs[0]) / np.sqrt(axis_norm_squared)
    duals[1] = metric @ legs[1]
    duals[2] = sqrt_det * np.cross(legs[0], legs[1])
    legs[2] = inverse_metric @ duals[2]
    if not (
        np.all(np.isfinite(legs))
        and np.all(np.isfinite(duals))
        and np.isfinite(face_speed)
    ):
        return None
    return {
        "lapse": lapse,
        "face_speed": face_speed,
        "sqrt_det": sqrt_det,
        "legs": legs,
        "duals": duals,
    }


def dg_package_data(
    tilde_d,
    tilde_ye,
    tilde_tau,
    tilde_s,
    tilde_b,
    tilde_phi,
    flux_tilde_d,
    flux_tilde_ye,
    flux_tilde_tau,
    flux_tilde_s,
    flux_tilde_b,
    flux_tilde_phi,
    lapse,
    shift,
    spatial_velocity_one_form,
    spatial_metric,
    rest_mass_density,
    electron_fraction,
    temperature,
    spatial_velocity,
    normal_covector,
    normal_vector,
    mesh_velocity,
    normal_dot_mesh_velocity,
    equation_of_state,
):
    # the ideal gas: epsilon = T / (Gamma - 1) and p = rho T
    specific_internal_energy = temperature / (_adiabatic_index - 1.0)
    pressure = rest_mass_density * temperature
    sound_speed_squared = min(
        max(
            _adiabatic_index
            * temperature
            / (1.0 + _adiabatic_index * temperature / (_adiabatic_index - 1.0)),
            0.0,
        ),
        1.0,
    )
    has_b_field = (
        np.sqrt(np.dot(tilde_b, tilde_b)) > _magnetic_field_magnitude_for_hydro
    )
    in_atmosphere = rest_mass_density <= _light_speed_density_cutoff
    shift_dot_normal = np.dot(shift, normal_covector)
    shift_and_mesh = shift_dot_normal + (
        0.0 if normal_dot_mesh_velocity is None else normal_dot_mesh_velocity
    )
    velocity_squared = min(
        max(np.dot(spatial_velocity, spatial_velocity_one_form), 0.0),
        1.0 - 1.0e-8,
    )
    velocity_dot_normal = np.dot(spatial_velocity, normal_covector)

    def dispersion(a_squared, sign, one_minus_a_squared=None):
        # The hydrodynamic speeds of the cleaning pair take 1 - a^2,
        # 1 - v^2 a^2 and the bracket of the discriminant by subtraction. The
        # fast speeds hand in 1 - a^2 and build the other two from it, as in
        # the C++ (see fast()).
        if one_minus_a_squared is None:
            one_minus_a_squared = 1.0 - a_squared
            one_minus_v2_a2 = 1.0 - velocity_squared * a_squared
            bracket = (
                one_minus_v2_a2 - velocity_dot_normal**2 * one_minus_a_squared
            )
        else:
            one_minus_v2_a2 = (
                1.0 - velocity_squared
            ) + velocity_squared * one_minus_a_squared
            bracket = (1.0 - velocity_squared) + (
                velocity_squared - velocity_dot_normal**2
            ) * one_minus_a_squared
        discriminant = np.sqrt(
            max(a_squared * (1.0 - velocity_squared) * bracket, 0.0)
        )
        return (
            lapse
            * (velocity_dot_normal * one_minus_a_squared + sign * discriminant)
            / one_minus_v2_a2
            - shift_and_mesh
        )

    def largest(sign):
        if not has_b_field and not in_atmosphere:
            return dispersion(sound_speed_squared, sign)
        return sign * lapse - shift_and_mesh

    def fast(sign):
        if not has_b_field or in_atmosphere:
            return largest(sign)
        comoving_b_squared = (
            np.einsum("i,ij,j", tilde_b, spatial_metric, tilde_b)
            * (1.0 - velocity_squared)
            + np.dot(tilde_b, spatial_velocity_one_form) ** 2
        ) / np.linalg.det(spatial_metric)
        enthalpy_density = (
            rest_mass_density * (1.0 + specific_internal_energy) + pressure
        )
        alfven_speed_squared = min(
            max(
                comoving_b_squared / (comoving_b_squared + enthalpy_density),
                0.0,
            ),
            1.0,
        )
        # As in the C++: 1 - a^2, 1 - v^2 a^2 and the bracket of the
        # discriminant are built from 1 - v_A^2, not taken by subtraction from
        # a^2, which is close to one where the field dominates.
        one_minus_alfven_speed_squared = min(
            max(
                enthalpy_density / (comoving_b_squared + enthalpy_density),
                0.0,
            ),
            1.0,
        )
        return dispersion(
            sound_speed_squared
            + alfven_speed_squared * (1.0 - sound_speed_squared),
            sign,
            (1.0 - sound_speed_squared) * one_minus_alfven_speed_squared,
        )

    # The return order matches dg_package_field_tags.
    return (
        tilde_d,
        tilde_ye,
        tilde_tau,
        tilde_s,
        tilde_b,
        tilde_phi,
        np.asarray(np.dot(flux_tilde_d, normal_covector)),
        np.asarray(np.dot(flux_tilde_ye, normal_covector)),
        np.asarray(np.dot(flux_tilde_tau, normal_covector)),
        np.einsum("ij,i->j", flux_tilde_s, normal_covector),
        np.einsum("ij,i->j", flux_tilde_b, normal_covector),
        np.asarray(np.dot(flux_tilde_phi, normal_covector)),
        np.asarray(largest(1.0)),
        np.asarray(largest(-1.0)),
        np.asarray(fast(1.0)),
        np.asarray(fast(-1.0)),
        normal_covector,
        lapse,
        np.asarray(shift_and_mesh),
        spatial_metric,
        rest_mass_density,
        spatial_velocity,
        np.asarray(pressure),
        np.asarray(specific_internal_energy),
        np.asarray(sound_speed_squared),
    )


def dg_boundary_terms(
    interior_tilde_d,
    interior_tilde_ye,
    interior_tilde_tau,
    interior_tilde_s,
    interior_tilde_b,
    interior_tilde_phi,
    interior_normal_dot_flux_tilde_d,
    interior_normal_dot_flux_tilde_ye,
    interior_normal_dot_flux_tilde_tau,
    interior_normal_dot_flux_tilde_s,
    interior_normal_dot_flux_tilde_b,
    interior_normal_dot_flux_tilde_phi,
    interior_largest_outgoing_char_speed,
    interior_largest_ingoing_char_speed,
    interior_fast_outgoing_char_speed,
    interior_fast_ingoing_char_speed,
    interior_interface_unit_normal,
    interior_interface_lapse,
    interior_interface_shift_plus_mesh_velocity_dot_normal,
    interior_interface_spatial_metric,
    interior_rest_mass_density,
    interior_spatial_velocity,
    interior_pressure,
    interior_specific_internal_energy,
    interior_sound_speed_squared,
    exterior_tilde_d,
    exterior_tilde_ye,
    exterior_tilde_tau,
    exterior_tilde_s,
    exterior_tilde_b,
    exterior_tilde_phi,
    exterior_normal_dot_flux_tilde_d,
    exterior_normal_dot_flux_tilde_ye,
    exterior_normal_dot_flux_tilde_tau,
    exterior_normal_dot_flux_tilde_s,
    exterior_normal_dot_flux_tilde_b,
    exterior_normal_dot_flux_tilde_phi,
    exterior_largest_outgoing_char_speed,
    exterior_largest_ingoing_char_speed,
    exterior_fast_outgoing_char_speed,
    exterior_fast_ingoing_char_speed,
    exterior_interface_unit_normal,
    exterior_interface_lapse,
    exterior_interface_shift_plus_mesh_velocity_dot_normal,
    exterior_interface_spatial_metric,
    exterior_rest_mass_density,
    exterior_spatial_velocity,
    exterior_pressure,
    exterior_specific_internal_energy,
    exterior_sound_speed_squared,
    use_strong_form,
):
    light_max = max(
        0.0,
        interior_largest_outgoing_char_speed,
        -exterior_largest_ingoing_char_speed,
    )
    light_min = min(
        0.0,
        interior_largest_ingoing_char_speed,
        -exterior_largest_outgoing_char_speed,
    )
    fast_max = max(
        0.0,
        interior_fast_outgoing_char_speed,
        -exterior_fast_ingoing_char_speed,
    )
    fast_min = min(
        0.0,
        interior_fast_ingoing_char_speed,
        -exterior_fast_outgoing_char_speed,
    )

    def hll(l_max, l_min, u_int, nf_int, u_ext, nf_ext):
        l_int = l_min if use_strong_form else l_max
        return np.asarray(
            (l_int * nf_int + l_min * nf_ext + l_max * l_min * (u_ext - u_int))
            / max(l_max - l_min, 1.0e-30)
        )

    tilde_d = hll(
        fast_max,
        fast_min,
        interior_tilde_d,
        interior_normal_dot_flux_tilde_d,
        exterior_tilde_d,
        exterior_normal_dot_flux_tilde_d,
    )
    tilde_ye = hll(
        fast_max,
        fast_min,
        interior_tilde_ye,
        interior_normal_dot_flux_tilde_ye,
        exterior_tilde_ye,
        exterior_normal_dot_flux_tilde_ye,
    )
    tilde_tau = hll(
        fast_max,
        fast_min,
        interior_tilde_tau,
        interior_normal_dot_flux_tilde_tau,
        exterior_tilde_tau,
        exterior_normal_dot_flux_tilde_tau,
    )
    tilde_phi = hll(
        light_max,
        light_min,
        interior_tilde_phi,
        interior_normal_dot_flux_tilde_phi,
        exterior_tilde_phi,
        exterior_normal_dot_flux_tilde_phi,
    )
    tilde_s = hll(
        fast_max,
        fast_min,
        interior_tilde_s,
        interior_normal_dot_flux_tilde_s,
        exterior_tilde_s,
        exterior_normal_dot_flux_tilde_s,
    )
    tilde_b = hll(
        light_max,
        light_min,
        interior_tilde_b,
        interior_normal_dot_flux_tilde_b,
        exterior_tilde_b,
        exterior_normal_dot_flux_tilde_b,
    )
    frame = _face_frame(
        interior_interface_lapse,
        exterior_interface_lapse,
        interior_interface_shift_plus_mesh_velocity_dot_normal,
        exterior_interface_shift_plus_mesh_velocity_dot_normal,
        interior_interface_spatial_metric,
        exterior_interface_spatial_metric,
        interior_interface_unit_normal,
        exterior_interface_unit_normal,
    )
    if frame is None:
        return (tilde_d, tilde_ye, tilde_tau, tilde_s, tilde_b, tilde_phi)

    # The normal part of the field with the light-speed bounds, the rest with
    # the fast bounds, in the element's orientation.
    n_lo = frame["duals"][0]
    n_up = frame["legs"][0]
    bn_int = np.dot(n_lo, interior_tilde_b)
    bn_ext = np.dot(n_lo, exterior_tilde_b)
    nfbn_int = np.dot(n_lo, interior_normal_dot_flux_tilde_b)
    nfbn_ext = np.dot(n_lo, exterior_normal_dot_flux_tilde_b)
    tilde_b = hll(
        light_max, light_min, bn_int, nfbn_int, bn_ext, nfbn_ext
    ) * n_up + hll(
        fast_max,
        fast_min,
        interior_tilde_b - bn_int * n_up,
        interior_normal_dot_flux_tilde_b - nfbn_int * n_up,
        exterior_tilde_b - bn_ext * n_up,
        exterior_normal_dot_flux_tilde_b - nfbn_ext * n_up,
    )

    # The five-wave fan, along the unit normal covector that is
    # lexicographically positive, with the side behind it as the left state,
    # in the frame turned with it.
    flip = n_lo[0] < 0.0 or (
        n_lo[0] == 0.0 and (n_lo[1] < 0.0 or (n_lo[1] == 0.0 and n_lo[2] < 0.0))
    )
    sign = -1.0 if flip else 1.0
    legs = np.array(frame["legs"])
    duals = np.array(frame["duals"])
    face_speed = frame["face_speed"]
    if flip:
        for a in (0, 2):
            legs[a] = -legs[a]
            duals[a] = -duals[a]
        face_speed = -face_speed
    interior = (
        interior_tilde_b,
        interior_normal_dot_flux_tilde_b,
        interior_largest_outgoing_char_speed,
        interior_largest_ingoing_char_speed,
        interior_rest_mass_density,
        interior_spatial_velocity,
        interior_pressure,
        interior_specific_internal_energy,
        interior_sound_speed_squared,
    )
    exterior = (
        exterior_tilde_b,
        exterior_normal_dot_flux_tilde_b,
        exterior_largest_outgoing_char_speed,
        exterior_largest_ingoing_char_speed,
        exterior_rest_mass_density,
        exterior_spatial_velocity,
        exterior_pressure,
        exterior_specific_internal_energy,
        exterior_sound_speed_squared,
    )
    left, right = (exterior, interior) if flip else (interior, exterior)

    def components(vector):
        return duals @ np.asarray(vector)

    velocity_left = components(left[5])
    velocity_right = components(right[5])
    for side, velocity in ((left, velocity_left), (right, velocity_right)):
        if not (
            side[4] > 0.0
            and side[7] > 0.0
            and side[6] > 0.0
            and np.dot(velocity, velocity) < 1.0
        ):
            return (tilde_d, tilde_ye, tilde_tau, tilde_s, tilde_b, tilde_phi)
    if (
        left[4] <= _light_speed_density_cutoff
        or right[4] <= _light_speed_density_cutoff
    ):
        return (tilde_d, tilde_ye, tilde_tau, tilde_s, tilde_b, tilde_phi)

    b_left = components(left[0])
    b_right = components(right[0])
    normal_flux_left = np.dot(duals[0], left[1])
    normal_flux_right = -np.dot(duals[0], right[1])
    pair_right_speed = max(left[2], -right[3])
    pair_left_speed = min(left[3], -right[2])
    if pair_left_speed >= 0.0:
        normal_field = b_left[0]
    elif pair_right_speed <= 0.0:
        normal_field = b_right[0]
    else:
        normal_field = (
            pair_right_speed * b_right[0]
            - pair_left_speed * b_left[0]
            + normal_flux_left
            - normal_flux_right
        ) / max(pair_right_speed - pair_left_speed, 1.0e-30)
    clamped_right_speed = max(0.0, pair_right_speed)
    clamped_left_speed = min(0.0, pair_left_speed)
    normal_field_flux = (
        clamped_right_speed * normal_flux_left
        - clamped_left_speed * normal_flux_right
        + clamped_right_speed * clamped_left_speed * (b_right[0] - b_left[0])
    ) / max(clamped_right_speed - clamped_left_speed, 1.0e-30)

    inverse_sqrt_det = 1.0 / frame["sqrt_det"]

    def state(side, velocity, b):
        return (
            side[4],
            side[7],
            side[6],
            side[8],
            velocity,
            b[1:3] * inverse_sqrt_det,
        )

    adiabatic_index = 1.0 + 0.5 * (
        left[6] / (left[4] * left[7]) + right[6] / (right[4] * right[7])
    )
    with np.errstate(all="ignore"):
        flux = _hlld_flux(
            state(left, velocity_left, b_left),
            state(right, velocity_right, b_right),
            normal_field * inverse_sqrt_det,
            adiabatic_index,
            face_speed,
        )
    if not np.all(np.isfinite(flux)):
        return (tilde_d, tilde_ye, tilde_tau, tilde_s, tilde_b, tilde_phi)

    def strong(interior_normal_dot_flux):
        return interior_normal_dot_flux if use_strong_form else 0.0

    scale = sign * frame["lapse"] * frame["sqrt_det"]
    momentum_flux = scale * np.asarray(flux[1:4]) @ duals
    field_flux = (
        np.array([sign * normal_field_flux, scale * flux[5], scale * flux[6]])
        @ legs
    )
    return (
        np.asarray(scale * flux[0] - strong(interior_normal_dot_flux_tilde_d)),
        tilde_ye,
        np.asarray(
            scale * flux[4] - strong(interior_normal_dot_flux_tilde_tau)
        ),
        momentum_flux - strong(interior_normal_dot_flux_tilde_s),
        field_flux - strong(interior_normal_dot_flux_tilde_b),
        tilde_phi,
    )
