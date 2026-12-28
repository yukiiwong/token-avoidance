"""Score one simulated rollout of a leader-follower pair."""
from typing import NamedTuple, Optional

import numpy as np

from . import idm
from .recoverability import DECISIONS, DT, END, MAIN, body_overlap, project, status_at
from .support import classify

STEP = 2 * DT      # s between two decisions


class Choice(NamedTuple):
    """What the simulator could choose from at one decision of the follower."""
    waypoints: np.ndarray                  # [token, 2, 2] positions after 0.2 and 0.4 s, in m, in scene coordinates
    logits: np.ndarray                     # [token] scores before any cutoff
    position: np.ndarray                   # [2] position of the follower at the decision
    selected: Optional[int] = None         # token that was drawn
    valid: Optional[np.ndarray] = None     # [token] tokens to consider


def score(leader, follower, heading, leader_size, follower_size, choices=None, limits=MAIN, active=True):
    """Status at every decision, the first loss, the support classes, the braking and an IDM follower.

    leader, follower [25, 2]       positions every 0.2 s from 0 to 4.8 s; index 0 is where the simulator starts
    heading                        heading of the leader at the start, in rad; it defines the longitudinal axis
    leader_size, follower_size     length and width in m
    choices                        {k: Choice} for the decisions 3 to 11, or a function of k; without it the support
                                   classes are left out
    active                         False if the simulator does not move the follower
    """
    leader, follower = np.asarray(leader, dtype=np.float64), np.asarray(follower, dtype=np.float64)
    if leader.shape != (END + 1, 2) or follower.shape != (END + 1, 2):
        raise ValueError(f"expected {END + 1} positions per vehicle")
    origin = follower[6]
    lx, ly = project(leader, origin, heading)
    fx, fy = project(follower, origin, heading)
    half_length = 0.5 * (float(leader_size[0]) + float(follower_size[0]))
    half_width = 0.5 * (float(leader_size[1]) + float(follower_size[1]))
    geometry = (fx, fy, lx, ly, half_length, half_width)
    states = {k: status_at(*geometry, 2 * k, limits) for k in DECISIONS}
    out = {"status": "".join(states[k]["status"] for k in DECISIONS), "states": states,
           "overlap": body_overlap(*geometry), "in_p1": bool(active) and states[3]["status"] == "R",
           "left_r": None, "loss": None}
    if not out["in_p1"]:
        return out

    def support(k):
        choice = choices(k) if callable(choices) else choices[k]
        px, py = project(np.asarray(choice.position)[None], origin, heading)
        along, across = project(np.asarray(choice.waypoints, dtype=np.float64).reshape(-1, 2), origin, heading)
        found = classify(states[k]["speed_low"], states[k]["speed_high"], along.reshape(-1, 2) - px[0],
                         across.reshape(-1, 2) - py[0], np.asarray(choice.logits, dtype=np.float64),
                         lx[2 * k:END + 1] - px[0], half_length, limits, choice.valid, choice.selected)
        return {"k": k, **found}

    out["left_r"] = next((k for k in DECISIONS if states[k]["status"] != "R"), None)
    lost = out["left_r"] is not None and states[out["left_r"]]["status"] in "MU"
    if lost:
        out["loss"] = {"k": out["left_r"], "partial": states[out["left_r"]]["status"] == "M"}
    if choices is not None:
        out["first_decision"] = support(3)
        if lost:
            out["before_loss"] = support(out["left_r"] - 1)
    speeds = {"last step": max(0.0, (fx[6] - fx[5]) / DT), "slowest": states[3]["speed_low"],
              "fastest": states[3]["speed_high"]}
    out["idm"] = {name: idm.follow(*geometry, speed, limits.brake) for name, speed in speeds.items()}
    out["braking"] = braking_steps(geometry, states, last=out["loss"]["k"] - 1 if lost else 10)
    return out


def braking_steps(geometry, states, last=10):
    """Deceleration of the follower over 0.4 s next to the IDM command and the required deceleration.

    A step starts in a recoverable state and ends in an assessable one. Speeds are the midpoints of the intervals of
    compatible speeds. All decelerations are positive for braking, in m/s^2.
    """
    fx, fy, lx, ly, half_length, half_width = geometry
    v_desired = idm.desired_speed(fx)
    out = []
    for k in range(3, last + 1):
        now, then = states[k], states[k + 1]
        if now["status"] != "R" or then["status"] == "X":
            continue
        i = 2 * k
        speed = 0.5 * (now["speed_low"] + now["speed_high"])
        speed_next = 0.5 * (then["speed_low"] + then["speed_high"])
        lead_speed = float((lx[i] - lx[i - 1]) / DT)
        acc = idm.command(float(fx[i]), speed, float(lx[i]), max(0.0, lead_speed), v_desired, 2 * half_length,
                          float(abs(ly[i] - fy[i])), 2 * half_width)
        out.append({"k": k, "margin": now["margin_min"], "gap": now["gap"], "speed": speed,
                    "deceleration": (speed - speed_next) / STEP, "idm": -acc,
                    "required": max(speed - lead_speed, 0.0) ** 2 / (2 * max(now["gap"], 0.1))})
    return out
