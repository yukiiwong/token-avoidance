"""Search and check one physical trajectory (a witness) that follows a token and then avoids contact.

The leader follows its sampled positions, linear in between. The follower starts at position zero, passes through the
two waypoints of the token and brakes at the limit from the second one until it stands or the horizon ends.

The search is a linear program over the speeds at evenly spaced knots. verify_witness then recomputes the motion and the
smallest gap in closed form, without the matrices of the program. A gap that is violated between two knots or during the
final braking is added as a further constraint and the program is solved again. If no witness is found, that says
nothing about trajectories outside this family.
"""
import numpy as np
from scipy.optimize import linprog


def _brake_distance(speed, lag, brake):
    moving_time = min(lag, max(0.0, speed) / brake)
    return moving_time * (speed - 0.5 * brake * moving_time)


def _gap_extremum(gap, relative_speed, acceleration, duration):
    """Exact minimum and local argmin on one constant-acceleration segment."""
    times = [0.0, duration]
    if acceleration != 0.0:
        stationary = relative_speed / acceleration
        if 0.0 < stationary < duration:
            times.append(stationary)
    return min(
        (gap + t * (relative_speed - 0.5 * acceleration * t), t)
        for t in times
    )


def verify_witness(
    velocities,
    v_bounds,
    token_displacements,
    leader_centers_relative_m,
    half_length_sum_m,
    *,
    dt=0.2,
    a_min=-3.0,
    a_max=1.0,
    displacement_tolerance=1e-5,
    clearance_epsilon=1e-6,
    numerical_tolerance=1e-8,
):
    """Recompute dynamics and all clearance minima without the LP matrices.

    The explicit numerical tolerance applies to speed, acceleration, and
    displacements. The recomputed minimum clearance must exceed epsilon.
    Returned times in seconds are measured from the start of the token.
    """
    speed = np.asarray(velocities, dtype=float)
    low, high = v_bounds
    targets = np.asarray(token_displacements, dtype=float)
    lead = np.asarray(leader_centers_relative_m, dtype=float)
    subdivisions, remainder = divmod(speed.size - 1, 2)
    if speed.ndim != 1 or subdivisions < 1 or remainder or not np.isfinite(speed).all():
        raise ValueError("Expected 2 * subdivisions + 1 finite velocity knots.")
    if lead.ndim != 1 or lead.size < 3 or not np.isfinite(lead).all():
        raise ValueError("Expected finite leader centers at the initial and later times.")
    step = dt / subdivisions
    brake = -a_min
    position = 0.0
    displacements = []
    token_min = (float("inf"), 0.0)
    previous_position = 0.0
    accelerations = []
    for index, (start, end) in enumerate(zip(speed[:-1], speed[1:])):
        cell, subcell = divmod(index, subdivisions)
        lead_slope = (lead[cell + 1] - lead[cell]) / dt
        lead_position = lead[cell] + lead_slope * (subcell * step)
        acceleration = (end - start) / step
        accelerations.append(acceleration)
        gap, local_time = _gap_extremum(
            lead_position - position - half_length_sum_m,
            lead_slope - start,
            acceleration,
            step,
        )
        token_min = min(token_min, (gap, index * step + local_time))
        position += step * (start + 0.5 * acceleration * step)
        if subcell == subdivisions - 1:
            displacements.append(position - previous_position)
            previous_position = position

    tail_min = (lead[2] - position - half_length_sum_m, 2 * dt)
    stop_lag = max(0.0, speed[-1]) / brake
    for index in range(2, len(lead) - 1):
        left, right = (index - 2) * dt, (index - 1) * dt
        cuts = [left, stop_lag, right] if left < stop_lag < right else [left, right]
        lead_slope = (lead[index + 1] - lead[index]) / dt
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            follower_position = position + _brake_distance(speed[-1], lo, brake)
            lead_position = lead[index] + lead_slope * (lo - left)
            follower_speed = max(0.0, speed[-1] - brake * lo)
            acceleration = a_min if lo < stop_lag else 0.0
            gap, local_time = _gap_extremum(
                lead_position - follower_position - half_length_sum_m,
                lead_slope - follower_speed,
                acceleration,
                hi - lo,
            )
            tail_min = min(tail_min, (gap, 2 * dt + lo + local_time))

    minimum_gap, minimum_time = min(token_min, tail_min)
    displacement_errors = np.asarray(displacements) - targets
    min_acceleration, max_acceleration = min(accelerations), max(accelerations)
    valid_dynamics = bool(
        low - numerical_tolerance <= speed[0] <= high + numerical_tolerance
        and speed.min() >= -numerical_tolerance
        and min_acceleration >= a_min - numerical_tolerance
        and max_acceleration <= a_max + numerical_tolerance
        and np.all(np.abs(displacement_errors) <= displacement_tolerance + numerical_tolerance)
    )
    return {
        "verified": bool(valid_dynamics and minimum_gap > clearance_epsilon),
        "valid_dynamics": valid_dynamics,
        "displacement_errors_m": displacement_errors.tolist(),
        "start_speed_mps": float(speed[0]),
        "terminal_speed_mps": float(speed[-1]),
        "terminal_position_m": float(position),
        "min_speed_mps": float(speed.min()),
        "min_acceleration_mps2": float(min_acceleration),
        "max_acceleration_mps2": float(max_acceleration),
        "minimum_gap_m": float(minimum_gap),
        "minimum_gap_time_s": float(minimum_time),
        "token_minimum_gap_m": float(token_min[0]),
        "token_minimum_gap_time_s": float(token_min[1]),
        "suffix_minimum_gap_m": float(tail_min[0]),
        "suffix_minimum_gap_time_s": float(tail_min[1]),
    }


def construct_witness(
    v_bounds,
    token_displacements,
    leader_centers_relative_m,
    half_length_sum_m,
    *,
    dt=0.2,
    subdivisions=20,
    a_min=-3.0,
    a_max=1.0,
    displacement_tolerance=1e-5,
    clearance_epsilon=1e-6,
    max_refinements=12,
):
    """Search one token over the full input speed interval, then verify.

    Supply the two projected per-step displacements in meters. Leader centers
    in meters are relative to the follower center at time zero, sampled every
    dt and including the initial leader center. Clearance epsilon is in meters.
    A singleton v_bounds fixes initial speed. An empty interval cannot produce
    a witness and is given a separate status.
    """
    start = np.asarray(v_bounds, dtype=float)
    target = np.asarray(token_displacements, dtype=float)
    lead = np.asarray(leader_centers_relative_m, dtype=float)
    if start.shape != (2,) or target.shape != (2,):
        raise ValueError("Expected two speed limits and two token displacements.")
    if lead.ndim != 1 or len(lead) < 3 or not np.isfinite(lead).all():
        raise ValueError("Expected at least three finite leader center samples.")
    constants = [dt, half_length_sum_m, a_min, a_max, displacement_tolerance, clearance_epsilon]
    if not np.isfinite(constants).all() or not np.isfinite(target).all():
        raise ValueError("Expected finite constants and token displacements.")
    if not np.isfinite(start).all():
        raise ValueError("Expected finite speed limits.")
    if (
        dt <= 0 or half_length_sum_m < 0 or a_min >= 0 or a_max < 0
        or displacement_tolerance < 0 or clearance_epsilon < 0
        or not isinstance(subdivisions, (int, np.integer)) or subdivisions < 1
        or not isinstance(max_refinements, (int, np.integer)) or max_refinements < 0
    ):
        raise ValueError("Invalid time step, footprint, acceleration, tolerance, or mesh.")
    lower_speed, upper_speed = max(0.0, start[0]), start[1]
    if lower_speed > upper_speed:
        return {"verified": False, "status": "empty_history_speed_interval"}

    count = 2 * subdivisions
    step = dt / subdivisions
    brake = -a_min
    clearance_target = clearance_epsilon + 1e-8
    eye = np.eye(count + 1)
    ds = eye[1:] - eye[:-1]
    xs = np.vstack([np.zeros(count + 1), np.cumsum(0.5 * step * (eye[:-1] + eye[1:]), axis=0)])
    leader_times = dt * np.arange(len(lead))
    knot_times = step * np.arange(count + 1)
    d_rows = np.array([xs[subdivisions], xs[-1] - xs[subdivisions]])
    bound_rows = [ds, -ds, xs]
    bound_values = [
        np.full(count, a_max * step),
        np.full(count, -a_min * step),
        np.interp(knot_times, leader_times, lead) - half_length_sum_m - clearance_target,
    ]
    if displacement_tolerance > 0:
        bound_rows.extend([d_rows, -d_rows])
        bound_values.extend([target + displacement_tolerance, -target + displacement_tolerance])
    fixed_displacements = displacement_tolerance == 0
    bounds = [(lower_speed, upper_speed)] + [(0.0, None)] * count
    lp_options = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}

    for iteration in range(max_refinements + 1):
        result = linprog(
            eye[-1],
            A_ub=np.vstack(bound_rows),
            b_ub=np.concatenate(bound_values),
            A_eq=d_rows if fixed_displacements else None,
            b_eq=target if fixed_displacements else None,
            bounds=bounds,
            method="highs",
            options=lp_options,
        )
        if not result.success:
            return {
                "verified": False,
                "status": "inner_lp_infeasible" if result.status == 2 else "inner_lp_solver_failure",
                "solver_status": int(result.status),
                "refinements": iteration,
            }
        verify = verify_witness(
            result.x,
            (lower_speed, upper_speed),
            target,
            lead,
            half_length_sum_m,
            dt=dt,
            a_min=a_min,
            a_max=a_max,
            displacement_tolerance=displacement_tolerance,
            clearance_epsilon=clearance_epsilon,
        )
        if verify["verified"]:
            return {
                **verify,
                "status": "verified",
                "refinements": iteration,
                "subdivisions_per_step": subdivisions,
                "velocity_knots_mps": result.x.tolist(),
            }
        if not verify["valid_dynamics"]:
            return {**verify, "status": "dynamics_verification_failed", "refinements": iteration}
        if iteration == max_refinements:
            return {**verify, "status": "inner_refinement_limit", "refinements": iteration}

        # An exact interior violation gives an affine follower position row.
        if verify["token_minimum_gap_m"] <= clearance_epsilon:
            time = verify["token_minimum_gap_time_s"]
            index = min(int(time / step), count - 1)
            offset = np.clip(time - knot_times[index], 0.0, step)
            next_coefficient = 0.5 * offset**2 / step
            row = xs[index] + (offset - next_coefficient) * eye[index] + next_coefficient * eye[index + 1]
            ceiling = np.interp(time, leader_times, lead) - half_length_sum_m - clearance_target
            bound_rows.append(row[None, :])
            bound_values.append(np.array([ceiling]))

        # The exact brake-distance function is convex in terminal speed.
        # A tangent at the violating speed gives a necessary linear inequality.
        if verify["suffix_minimum_gap_m"] <= clearance_epsilon:
            time = verify["suffix_minimum_gap_time_s"]
            lag = max(0.0, time - 2 * dt)
            speed = max(0.0, result.x[-1])
            slope = min(lag, speed / brake)
            intercept = _brake_distance(speed, lag, brake) - slope * speed
            row = xs[-1] + slope * eye[-1]
            ceiling = np.interp(time, leader_times, lead) - half_length_sum_m - clearance_target
            bound_rows.append(row[None, :])
            bound_values.append(np.array([ceiling - intercept]))

    raise AssertionError("Refinement loop must return a status.")
