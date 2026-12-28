"""Speed intervals against analytic cases and against motions that are integrated independently."""
import numpy as np

from token_avoidance.kinematics import distance_bounds, history_speed_interval, terminal_speed_interval

DT, ACCEL, BRAKE = 0.2, 1.0, 3.0


def drive(speed, acceleration, fine_dt):
    """Displacement of every interval [..., interval] and final speed for piecewise constant acceleration."""
    moved = np.zeros(acceleration.shape[:-1])
    for j in range(acceleration.shape[-2]):
        for i in range(acceleration.shape[-1]):
            a = acceleration[..., j, i]
            after = speed + fine_dt * a
            stops = after < 0
            t = np.where(stops, speed / np.where(stops, -a, 1), fine_dt)
            moved[..., j] += speed * t + 0.5 * a * t**2
            speed = np.maximum(after, 0)
    return moved, speed


def test_extreme_motions_leave_one_speed():
    t = DT * np.arange(7)
    steps = np.stack([np.diff(4 * t + 0.5 * ACCEL * t**2), np.diff(4 * t - 0.5 * BRAKE * t**2)])
    ok, low, high = history_speed_interval(steps, displacement_tolerance=1e-12)
    assert ok.all()
    np.testing.assert_allclose(low, [4 + ACCEL * 1.2, 4 - BRAKE * 1.2], atol=1e-4)
    np.testing.assert_allclose(high, low, atol=1e-4)


def test_impossible_positions_are_rejected():
    steps = np.array([[.5, .5, .5, .5, .5, 1.0], [0, -.003, 0, 0, 0, 0], [.2, .2, .2, .2, .2, np.nan]])
    ok, low, high = history_speed_interval(steps)
    assert not ok.any() and np.isnan(low).all() and np.isnan(high).all()


def test_envelopes_equal_numerical_integrals():
    rng = np.random.default_rng(1)
    start = rng.uniform(0, 1, 128)
    end = rng.uniform(np.maximum(0, start - BRAKE * DT), start + ACCEL * DT)
    t = np.linspace(0, DT, 5001)
    lower = np.maximum(0, np.maximum(start[:, None] - BRAKE * t, end[:, None] - ACCEL * (DT - t)))
    upper = np.minimum(start[:, None] + ACCEL * t, end[:, None] + BRAKE * (DT - t))
    low, high = distance_bounds(start, start, end, DT, ACCEL, BRAKE)
    area = lambda y: ((y[:, 1:] + y[:, :-1]) * 0.5 * np.diff(t)).sum(1)       # noqa: E731
    np.testing.assert_allclose(low, area(lower), atol=2e-9)
    np.testing.assert_allclose(high, area(upper), atol=2e-9)


def test_true_speed_lies_in_the_interval():
    rng = np.random.default_rng(2)
    speed = rng.uniform(0, 22, (16, 64))
    moved, final = drive(speed, rng.uniform(-BRAKE, ACCEL, (16, 64, 6, 4)), DT / 4)
    ok, low, high = history_speed_interval(moved)
    assert ok.all() and (low - 1e-8 <= final).all() and (final <= high + 1e-8).all()
    moved, final = drive(speed, rng.uniform(-BRAKE, ACCEL, (16, 64, 2, 5)), DT / 5)
    ok, low, high = terminal_speed_interval(speed, moved)
    assert ok.all() and (low - 1e-8 <= final).all() and (final <= high + 1e-8).all()
