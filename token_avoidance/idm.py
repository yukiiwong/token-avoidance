"""Intelligent Driver Model as the follower, from the same state and with the same leader path."""
import math

import numpy as np

from .recoverability import DT, END, EPS, LANE_PAD, MAIN, braking_margin

A_MAX, B_COMFORT, HEADWAY, GAP_MIN, DELTA = 1.0, 1.5, 1.5, 2.0, 4.0
DESIRED_SPEED_MIN = 1.0     # m/s
LOOK_AHEAD = 80.0           # m


def desired_speed(fx):
    """Highest speed in the first 1.2 s, at least 1 m/s."""
    return max(DESIRED_SPEED_MIN, *((fx[i + 1] - fx[i]) / DT for i in range(6)))


def command(fx, fv, lx, lv, v_desired, length_sum, lateral, width_sum, brake=MAIN.brake):
    """Acceleration for vehicle centres fx and lx and speeds fv and lv, kept within the limits."""
    free = A_MAX * (1.0 - (fv / v_desired) ** DELTA)
    separation = lx - fx
    if not 0 < separation < LOOK_AHEAD or lateral > width_sum / 2 + LANE_PAD:
        return max(-brake, min(A_MAX, free))
    gap = max(0.1, separation - length_sum / 2)
    desired = GAP_MIN + max(0.0, fv * HEADWAY + fv * (fv - lv) / (2.0 * math.sqrt(A_MAX * B_COMFORT)))
    return max(-brake, min(A_MAX, free - A_MAX * (desired / gap) ** 2))


def step(x, v, acc):
    if acc < 0.0 and v + acc * DT < 0.0:
        return x - v * v / (2.0 * acc), 0.0
    return x + v * DT + 0.5 * acc * DT * DT, v + acc * DT


def follow(fx, fy, lx, ly, half_length, half_width, start_speed, brake=MAIN.brake):
    """IDM follower from 1.2 s to the end of the forecast; the command is updated every 0.4 s.

    Returns its status at every decision and the first sample with a body overlap, or None.
    """
    length_sum, width_sum = 2 * half_length, 2 * half_width
    v_desired = desired_speed(fx)
    x, v, acc = float(fx[6]), float(start_speed), 0.0
    xs, vs = {6: x}, {6: v}
    for i in range(6, END):
        if (i - 6) % 2 == 0:
            lead_speed = max(0.0, (lx[i] - lx[i - 1]) / DT)
            acc = command(x, v, lx[i], lead_speed, v_desired, length_sum, abs(ly[i] - fy[6]), width_sum, brake)
        x, v = step(x, v, acc)
        xs[i + 1], vs[i + 1] = x, v
    statuses = []
    for i in range(6, END - 1, 2):
        gap = lx[i] - xs[i] - half_length
        margin = braking_margin(lx[None, i:END + 1], np.array([[gap]]), np.array([[vs[i]]]), brake)[0, 0]
        statuses.append("R" if margin > EPS else "U")
    overlap = next((j for j in range(7, END + 1)
                    if lx[j] - xs[j] - half_length <= EPS and abs(ly[j] - fy[6]) <= half_width), None)
    return {"statuses": statuses, "overlap": overlap}
