"""Synthetic followers behind a braking leader, for the demo and the tests. No data and no trained model."""
import numpy as np

from . import idm
from .recoverability import DT, END
from .rollout import Choice

SIZE = (4.5, 1.8)       # length and width of both vehicles in m


def vocabulary(speed_max=14.0, speed_step=0.2):
    """Tokens of 0.4 s with constant acceleration from -3 to 1 m/s^2 for every start speed on a grid."""
    speeds = np.arange(0.0, speed_max + 1e-9, speed_step)
    speed, acc = (x.ravel() for x in np.meshgrid(speeds, np.arange(-3.0, 1.01, 0.5), indexing="ij"))
    keep = speed + 2 * DT * acc >= -1e-9
    speed, acc = speed[keep], acc[keep]
    along = np.stack([speed * t + 0.5 * acc * t**2 for t in (DT, 2 * DT)], axis=-1)
    return speed, acc, np.stack((along, np.zeros_like(along)), axis=-1)


def braking_leader(start, speed, brake=3.0):
    t = DT * np.arange(END + 1)
    moving = np.minimum(t, speed / brake)
    x = start + speed * moving - 0.5 * brake * moving**2
    return np.column_stack((x, np.zeros_like(x)))


def simulate(response, rng, vocab=None, spread=0.45):
    """The scores prefer tokens near `response` times the IDM acceleration; one of the top five is drawn."""
    speed_of, acc_of, waypoints = vocabulary() if vocab is None else vocab
    v = 0.2 * rng.integers(20, 50)
    leader = braking_leader(SIZE[0] + rng.uniform(4.0, 14.0), v + 0.2 * rng.integers(-3, 4))
    x, positions, choices, v_desired = 0.0, [0.0], {}, max(v, 1.0)
    for k in range(END // 2):
        i = 2 * k
        lead_speed = max(0.0, (leader[i, 0] - leader[i - 1, 0]) / DT) if i else v
        wanted = response * idm.command(x, v, leader[i, 0], lead_speed, v_desired, 2 * SIZE[0], 0.0,
                                        2 * SIZE[1])
        logits = -((speed_of - v) / 0.02) ** 2 - 0.5 * ((acc_of - wanted) / spread) ** 2
        top = np.argsort(-logits, kind="stable")[:5]
        p = np.exp(logits[top] - logits[top].max())
        token = int(rng.choice(top, p=p / p.sum()))
        world = waypoints + np.array([x, 0.0])
        choices[k] = Choice(world, logits, np.array([x, 0.0]), token)
        positions += list(world[token, :, 0])
        x, v = positions[-1], max(0.0, round(v + 2 * DT * acc_of[token], 6))
    return {"leader": leader, "follower": np.column_stack((positions, np.zeros(END + 1))), "heading": 0.0,
            "leader_size": SIZE, "follower_size": SIZE, "choices": choices}
