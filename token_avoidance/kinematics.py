"""Longitudinal speeds that are compatible with a sequence of positions.

A vehicle is a point on one axis with speed >= 0 and acceleration in [a_min, a_max], which may change at any time
between two samples.

For one interval of length dt with speeds s and e at its ends, every admissible speed profile lies between
max(0, s - b t, e - a (dt - t)) and min(s + a t, e + b (dt - t)), where a = a_max and b = -a_min. Both envelopes are
admissible, so their integrals are the smallest and the largest displacement, and convex combinations reach every
displacement in between. If the first speed is only known to lie in an interval, the smallest and the largest
displacement follow from the slowest and the fastest first speed that can still reach e. Both bounds increase with e,
so two bisections give the complete interval of end speeds. Passing that interval from sample to sample loses no
information.
"""
import numpy as np


def distance_bounds(start_lower, start_upper, end_speed, dt, accel, brake):
    """Reachable displacement extremes conditional on a compatible end speed."""
    start_min = np.maximum(start_lower, end_speed - accel * dt)
    start_max = np.minimum(start_upper, end_speed + brake * dt)
    slope_sum = accel + brake

    # At the lower envelope's switch time, the descending forward and
    # ascending backward constraints coincide. Skip any negative portions.
    lower_switch = np.clip((start_min - end_speed + accel * dt) / slope_sum, 0, dt)
    duration_from_start = np.minimum(lower_switch, start_min / brake)
    duration_from_end = np.minimum(dt - lower_switch, end_speed / accel)
    lower_distance = (
        start_min * duration_from_start
        - 0.5 * brake * duration_from_start**2
        + end_speed * duration_from_end
        - 0.5 * accel * duration_from_end**2
    )

    upper_switch = np.clip((end_speed + brake * dt - start_max) / slope_sum, 0, dt)
    remaining = dt - upper_switch
    upper_distance = (
        start_max * upper_switch
        + 0.5 * accel * upper_switch**2
        + end_speed * remaining
        + 0.5 * brake * remaining**2
    )
    return lower_distance, upper_distance


def advance_speed_interval(start_lower, start_upper, distance, dt, accel, brake, tolerance):
    """Update speed interval for one displacement, within a positional tolerance."""
    speed_min = np.maximum(0.0, start_lower - brake * dt)
    speed_max = start_upper + accel * dt
    actual_distance_min = distance_bounds(
        start_lower, start_upper, speed_min, dt, accel, brake
    )[0]
    actual_distance_max = distance_bounds(
        start_lower, start_upper, speed_max, dt, accel, brake
    )[1]
    requested_min = distance - tolerance
    requested_max = distance + tolerance
    feasible = (requested_max >= actual_distance_min) & (requested_min <= actual_distance_max)
    if not np.any(feasible):
        return feasible, speed_min, speed_max

    lower_left, lower_right = speed_min.copy(), speed_max.copy()
    upper_left, upper_right = speed_min.copy(), speed_max.copy()
    # 52 rounds reach double-precision scale in the relevant speed range.
    # The outer bisection brackets conservatively retain boundary solutions.
    for _ in range(52):
        lower_mid = (lower_left + lower_right) * 0.5
        upper_mid = (upper_left + upper_right) * 0.5
        attainable_max = distance_bounds(
            start_lower, start_upper, lower_mid, dt, accel, brake
        )[1]
        attainable_min = distance_bounds(
            start_lower, start_upper, upper_mid, dt, accel, brake
        )[0]
        lower_ok = attainable_max >= requested_min
        upper_ok = attainable_min <= requested_max
        lower_left = np.where(lower_ok, lower_left, lower_mid)
        lower_right = np.where(lower_ok, lower_mid, lower_right)
        upper_left = np.where(upper_ok, upper_mid, upper_left)
        upper_right = np.where(upper_ok, upper_right, upper_mid)
    return feasible & (lower_left <= upper_right), lower_left, upper_right


def terminal_speed_interval(
    v0, displacements, dt=0.2, a_min=-3.0, a_max=1.0,
    position_tolerance=1e-9, initial_speed_tolerance=0.0,
):
    """Return (feasible, lowest terminal speed, highest terminal speed).

    The last axis of displacements indexes successive observation intervals.
    For a [pair, token, interval] array, pass per-pair speeds as v0[:, None].
    Each signed displacement has its own absolute tolerance window. Setting
    initial_speed_tolerance > 0 widens the shared initial speed estimate.
    Invalid rows return false and NaN bounds, with no implicit fallback.
    """
    scalars = (dt, a_min, a_max, position_tolerance, initial_speed_tolerance)
    if not (np.isfinite(scalars).all() and dt > 0 and a_min < 0 < a_max
            and position_tolerance >= 0 and initial_speed_tolerance >= 0):
        raise ValueError("invalid longitudinal kinematic parameters")
    arrays = np.asarray(displacements, dtype=np.float64)
    initial = np.asarray(v0, dtype=np.float64)
    if arrays.ndim == 0 or arrays.shape[-1] == 0:
        raise ValueError("displacements must include at least one interval")
    leading_shape = np.broadcast_shapes(initial.shape, arrays.shape[:-1])
    initial = np.broadcast_to(initial, leading_shape)
    arrays = np.broadcast_to(arrays, (*leading_shape, arrays.shape[-1]))
    valid = np.isfinite(initial) & (initial + initial_speed_tolerance >= 0)
    valid &= np.isfinite(arrays).all(axis=-1)
    arrays = np.where(valid[..., None], arrays, 0)
    initial = np.where(valid, initial, 0)
    lower = np.maximum(0, initial - initial_speed_tolerance)
    upper = initial + initial_speed_tolerance
    for distance in np.moveaxis(arrays, -1, 0):
        feasible, new_lower, new_upper = advance_speed_interval(
            lower, upper, distance, dt, a_max, -a_min, position_tolerance
        )
        valid &= feasible
        lower = np.where(valid, new_lower, 0)
        upper = np.where(valid, new_upper, 0)
    return valid, np.where(valid, lower, np.nan), np.where(valid, upper, np.nan)


def history_speed_interval(
    displacements, dt=0.2, a_min=-3.0, a_max=1.0, displacement_tolerance=1e-9
):
    """Return (compatible, min_last_speed, max_last_speed) for observed increments.

    The last input axis indexes increments. Earlier axes can index arbitrary
    batches. Infeasible or nonfinite rows have false and NaN speed bounds.
    """
    params = np.asarray((dt, a_min, a_max, displacement_tolerance), dtype=np.float64)
    if not (np.isfinite(params).all() and dt > 0 and a_min < 0 < a_max
            and displacement_tolerance >= 0):
        raise ValueError("invalid longitudinal prefix parameters")
    increments = np.asarray(displacements, dtype=np.float64)
    if increments.ndim == 0 or increments.shape[-1] == 0:
        raise ValueError("an initial position and at least one later position are required")
    brake = -a_min
    valid = np.isfinite(increments).all(axis=-1)
    increments = np.where(valid[..., None], increments, 0.0)
    first_d = increments[..., 0]
    possible_distance_hi = first_d + displacement_tolerance
    valid &= possible_distance_hi >= 0.0
    speed_lower = np.maximum(
        (first_d - displacement_tolerance) / dt - 0.5 * a_max * dt, 0.0
    )
    hi_clamped = np.maximum(possible_distance_hi, 0.0)
    brake_distance_threshold = 0.5 * brake * dt**2
    speed_upper = np.where(
        hi_clamped <= brake_distance_threshold,
        np.sqrt(2.0 * brake * hi_clamped),
        hi_clamped / dt + 0.5 * brake * dt,
    )
    valid &= speed_lower <= speed_upper
    speed_lower = np.where(valid, speed_lower, 0.0)
    speed_upper = np.where(valid, speed_upper, 0.0)

    for distance in np.moveaxis(increments, -1, 0):
        compatible, lower, upper = advance_speed_interval(
            speed_lower, speed_upper, distance, dt, a_max, brake, displacement_tolerance
        )
        valid &= compatible
        speed_lower = np.where(valid, lower, 0.0)
        speed_upper = np.where(valid, upper, 0.0)
    return valid, np.where(valid, speed_lower, np.nan), np.where(valid, speed_upper, np.nan)


def speed_interval_from_position_history(
    positions, dt=0.2, a_min=-3.0, a_max=1.0, displacement_tolerance=1e-9
):
    """Use all supplied positions, including the anchor and initial sample.

    Seven 0.2-s samples at times 0.0 through 1.2 s produce six displacement
    constraints. Six samples at times 0.2 through 1.2 s produce five.
    """
    position_samples = np.asarray(positions, dtype=np.float64)
    if position_samples.ndim == 0 or position_samples.shape[-1] < 2:
        raise ValueError("position history must have at least two samples")
    return history_speed_interval(
        np.diff(position_samples, axis=-1), dt, a_min, a_max, displacement_tolerance
    )
