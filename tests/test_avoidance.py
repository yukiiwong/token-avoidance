"""Margins, statuses, witnesses and support classes against direct calculations and cases with a known answer."""
import numpy as np

from token_avoidance import synthetic
from token_avoidance.recoverability import DT, END, MAIN, Limits, brake_distance, braking_margin, status_at
from token_avoidance.rollout import score
from token_avoidance.summary import share, summarize
from token_avoidance.support import classify
from token_avoidance.witness import construct_witness, verify_witness


def test_margin_equals_a_fine_search():
    rng = np.random.default_rng(1)
    for _ in range(50):
        lead = np.cumsum(np.r_[0, rng.uniform(0, 2, 15)])[None]
        speed, gap = rng.uniform(0, 10), rng.uniform(0, 15)
        t = np.linspace(0, DT * 15, 150_001)
        path = np.interp(t, DT * np.arange(16), lead[0])
        direct = (gap + path - brake_distance(speed, t, 3.0)).min()
        margin = braking_margin(lead, np.array([[gap]]), np.array([[speed]]), 3.0)[0, 0]
        assert abs(margin - direct) < 1e-4 and margin <= direct + 1e-12


def straight(speed, gap):
    """Follower with constant speed behind a standing leader; the positions fit a range of speeds around `speed`."""
    fx = speed * DT * np.arange(END + 1)
    lx = np.full(END + 1, fx[6] + 4.5 + gap)
    zero = np.zeros(END + 1)
    return fx, zero, lx, zero, 4.5, 1.8


def test_status_depends_on_the_stopping_distance():
    ends = status_at(*straight(6.0, 20.0), 6)
    low, high = ends["speed_low"], ends["speed_high"]
    assert low < 6.0 < high
    for gap, expected in ((high**2 / 6 + .01, "R"), (6.0**2 / 6, "M"), (low**2 / 6 - .01, "U")):
        assert status_at(*straight(6.0, gap), 6)["status"] == expected
    assert status_at(*straight(6.0, low**2 / 6 - .01), 6, Limits(brake=6.0))["status"] == "R"


def test_states_that_cannot_be_assessed():
    fx, fy, lx, ly, length, width = straight(6.0, 20.0)
    jump = fx.copy()
    jump[6:] += 1.0
    assert status_at(jump, fy, lx, ly, length, width, 6)["reasons"] == ["kinematic incompatibility"]
    assert status_at(fx, fy, lx, ly + 2.2, length, width, 6)["reasons"] == ["lateral offset"]
    assert status_at(fx, np.linspace(0, 4, END + 1), lx, ly, length, width, 6)["reasons"] == ["lateral excursion"]


def test_witness_passes_between_the_samples():
    # every 0.2 s sample is clear by 1 cm, but the only possible profile touches the leader in between
    lead = [4.01, 4.75, 5.57]
    motion = verify_witness([4.0, 3.4, 2.8], [4.0, 4.0], [0.74, 0.62], lead, 4.0)
    assert motion["valid_dynamics"] and not motion["verified"]
    np.testing.assert_allclose([motion["token_minimum_gap_m"], motion["token_minimum_gap_time_s"]], [-0.005, 0.1])
    found = construct_witness([4.0, 4.0], [0.74, 0.62], lead, 4.0, displacement_tolerance=0)
    assert not found["verified"]
    # a varying acceleration within the token is allowed
    assert construct_witness([4.0, 4.0], [0.8, 0.7], [20, 20.5, 21, 21.5], 4.0, displacement_tolerance=0)["verified"]


def test_support_classes():
    """Standing leader; only the token with 3 m/s^2 of braking from 6 m/s stops in time."""
    acc = np.array([0.0, -0.5, -1.0, -1.5, -2.0, -2.5, -3.0])
    t = np.array([DT, 2 * DT])
    along = 6.0 * t + 0.5 * acc[:, None] * t**2
    across = np.zeros_like(along)
    lead = np.full(16, 4.5 + 6.0**2 / 6 + 0.01)
    favour = lambda p: np.log(np.r_[np.full(6, (1 - p) / 6), p])        # noqa: E731
    cases = ((favour(0.5), "native support"), (favour(0.10), "truncation within nucleus"),
             (favour(0.01), "low probability"))
    for logits, expected in cases:
        found = classify(6.0, 6.0, along, across, logits, lead, 4.5)
        assert found["class"] == expected and found["candidates"] == 1 and found["verified_token"] == 6
    assert classify(6.0, 6.0, along[:6], across[:6], np.zeros(6), lead, 4.5)["class"] == "vocabulary gap"


def test_diagnosis_of_synthetic_followers():
    vocab = synthetic.vocabulary()
    lost = {}
    for response in (0.4, 1.0):
        rng = np.random.default_rng(3)
        results = [score(**synthetic.simulate(response, rng, vocab)) for _ in range(40)]
        table = summarize(list(range(40)), results)
        lost[response] = table["lost later"]["share"]
        assert len(set(table["idm stays recoverable"])) == 1
        for r in results:
            if r["loss"] is None and r["left_r"] is None and r["in_p1"]:
                assert r["overlap"] is None
    assert lost[0.4] > 0.5 and lost[1.0] < 0.1


def test_share_resamples_pairs():
    value = share(["a"] * 10 + ["b"] * 10, [1] * 10 + [0] * 10)
    assert value["share"] == 0.5 and value["interval"] == [0.0, 1.0] and MAIN.brake == 3.0
