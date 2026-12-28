"""Braking margin and the status of a follower: recoverable, mixed, unrecoverable or not assessable.

Positions are sampled every 0.2 s from the start of the forecast (index 0) to 4.8 s (index 24). Decision k is taken at
0.4 k s, which is index 2 k. The first decision that has 1.2 s of history is k = 3.
"""
import math
from typing import NamedTuple

import numpy as np

from .kinematics import speed_interval_from_position_history

DT = 0.2            # s between two positions
END = 24            # index of the end of the forecast, 4.8 s
WINDOW = 6          # displacements used for the speed interval, 1.2 s
DECISIONS = range(3, 12)
EPS = 1e-6          # m, numerical clearance
CORRIDOR = 0.75     # m, largest lateral excursion of the follower
LANE_PAD = 0.30     # m, added to the half widths when leader and follower are compared


class Limits(NamedTuple):
    """Largest braking and acceleration of the follower in m/s^2, both positive."""
    brake: float = 3.0
    accel: float = 1.0


MAIN = Limits()
HARDER_BRAKING = Limits(brake=6.0)
STRONGER_ACCELERATION = Limits(accel=2.0)


def project(points, origin, heading):
    """Coordinates along and across a heading, relative to origin."""
    axis = np.array([math.cos(heading), math.sin(heading)])
    normal = np.array([-math.sin(heading), math.cos(heading)])
    delta = np.asarray(points, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    return delta @ axis, delta @ normal


def brake_distance(speed, elapsed, brake):
    """Distance travelled within `elapsed` under constant braking to a stop."""
    effective = np.minimum(elapsed, speed / brake)
    return speed * effective - 0.5 * brake * effective**2


def braking_margin(lead, gap, speed, brake):
    """Smallest gap until the end of `lead` if the follower brakes at the limit from now on.

    lead [pair, frame] holds leader positions every 0.2 s, the first one now, linear in between. gap and speed are
    [pair, candidate]. The minimum is taken at the samples and where the speeds of both vehicles are equal.
    With a single leader position the horizon has ended and the margin is the gap.
    """
    if lead.shape[-1] == 1:
        return np.asarray(gap, dtype=float).copy()
    delta = np.diff(lead, axis=-1)
    knots = DT * np.arange(lead.shape[-1])
    relative = lead - lead[:, :1]
    v = speed[..., None]
    gap = gap[..., None]
    samples = gap + relative[:, None, :] - brake_distance(v, knots, brake)
    head = relative[:, None, :-1]
    lead_v = delta[:, None, :] / DT
    roots = (v - lead_v) / brake
    interior = (roots >= knots[:-1]) & (roots <= knots[1:]) & (roots <= v / brake)
    safe_time = np.where(interior, roots, knots[:-1])
    at_root = gap + head + lead_v * (safe_time - knots[:-1]) - brake_distance(v, safe_time, brake)
    return np.minimum(samples.min(axis=-1), np.where(interior, at_root, np.inf).min(axis=-1))


def status_at(fx, fy, lx, ly, half_length, half_width, index, limits=MAIN):
    """Status at a sample index from the positions of the preceding 1.2 s.

    fx, fy and lx, ly are follower and leader positions along and across the axis of the leader. half_length and
    half_width are the sums of the two half lengths and half widths.

    R  braking can avoid contact from every speed that is compatible with the positions
    M  from some of these speeds only
    U  from none of them
    X  not assessable; `reasons` lists why
    """
    start = index - WINDOW
    p = fx[start:index + 1]
    if not (np.isfinite(p).all() and np.isfinite(lx[start:]).all() and np.isfinite(fy[start:index + 1]).all()):
        return {"status": "X", "reasons": ["missing position"]}
    reasons = []
    if np.abs(fy[start:index + 1] - fy[index]).max() > CORRIDOR + EPS:
        reasons.append("lateral excursion")
    if abs(ly[index] - fy[index]) > half_width + LANE_PAD + EPS:
        reasons.append("lateral offset")
    gaps = lx[start:index + 1] - p - half_length
    between = np.min(np.minimum(lx[start:index], lx[start + 1:index + 1]) - p[1:] - half_length)
    if not (gaps > EPS).all() or not between > EPS:
        reasons.append("no gap")
    ok, low, high = speed_interval_from_position_history(
        p, dt=DT, a_min=-limits.brake, a_max=limits.accel, displacement_tolerance=0)
    if not bool(ok):
        reasons.append("kinematic incompatibility")
    if reasons:
        return {"status": "X", "reasons": reasons}
    low, high = float(low), float(high)
    gap = float(lx[index] - fx[index] - half_length)
    margin = braking_margin(lx[None, index:END + 1], np.array([[gap, gap]]), np.array([[high, low]]), limits.brake)[0]
    margin_min, margin_max = float(margin[0]), float(margin[1])
    status = "R" if margin_min > EPS else ("U" if margin_max <= EPS else "M")
    return {"status": status, "speed_low": low, "speed_high": high, "gap": gap,
            "margin_min": margin_min, "margin_max": margin_max}


def body_overlap(fx, fy, lx, ly, half_length, half_width, start=7):
    """First sample after 1.2 s at which the two bodies overlap along and across the axis, or None."""
    for j in range(start, END + 1):
        if lx[j] - fx[j] - half_length <= EPS and abs(ly[j] - fy[j]) <= half_width:
            return j
    return None
