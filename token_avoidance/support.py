"""Which motions of the vocabulary keep the option to avoid contact, and which of them can the sampler draw?"""
import numpy as np

from .kinematics import terminal_speed_interval
from .recoverability import CORRIDOR, DT, EPS, MAIN, braking_margin
from .witness import construct_witness

TOP_K = 5             # tokens that the simulator samples from
NUCLEUS = 0.95        # threshold of the nucleus sampling used for comparison
MAX_TRIES = 20        # tokens outside the top five that are searched for a witness
TOLERANCE = 1e-5      # m, displacement tolerance of the necessary checks
CLASSES = ("vocabulary gap", "native support", "truncation within nucleus", "low probability", "undetermined")


def softmax(logits):
    z = logits.astype(np.float64)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def classify(speed_low, speed_high, along, across, logits, lead, half_length, limits=MAIN, valid=None, selected=None):
    """Support class of one recoverable state.

    along, across [token, 2]  waypoints of every token after 0.2 and 0.4 s, relative to the follower now
    logits [token]            scores of the simulator before any cutoff
    lead [frame]              leader positions from now to the end of the horizon, relative to the follower now
    valid [token]             tokens to consider (default: all)
    selected                  token that the simulator drew (optional)

    Tokens that pass the necessary checks are `candidates`. A token counts as verified once a witness is found. Tokens
    are searched in rank order: the candidates among the top five, then, if there are none, the 20 highest-ranked
    candidates outside.
    """
    n = len(along)
    valid = np.ones(n, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    steps = np.diff(np.column_stack((np.zeros(n), along)), axis=-1)
    on_path = valid & (np.abs(across).max(axis=1) <= CORRIDOR + EPS)
    gaps = lead[None, 1:3] - along - half_length

    def candidates(low, high, tolerance):
        centre, spread = 0.5 * (low + high), 0.5 * (high - low)
        fits, slowest, _ = terminal_speed_interval(
            centre, steps, dt=DT, a_min=-limits.brake, a_max=limits.accel,
            position_tolerance=tolerance, initial_speed_tolerance=spread)
        fits = on_path & fits
        margin = braking_margin(lead[None, 2:], (gaps[:, -1] + 2 * tolerance)[None, :],
                                np.where(fits, slowest, 0.0)[None, :], limits.brake)[0]
        return fits & (gaps.min(axis=1) >= -EPS - 2 * tolerance) & (margin >= -EPS)

    def witness(j):
        found = construct_witness((speed_low, speed_high), steps[j], lead, float(half_length), dt=DT,
                                  a_min=-limits.brake, a_max=limits.accel, displacement_tolerance=0)
        return bool(found.get("verified"))

    outer = candidates(speed_low, speed_high, TOLERANCE)
    order = np.argsort(-logits, kind="stable")
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(1, n + 1)
    top = order[:TOP_K]
    p_full = softmax(logits)
    p_top = np.zeros(n)
    p_top[top] = softmax(logits[top])
    at_low, at_high = candidates(speed_low, speed_low, TOLERANCE), candidates(speed_high, speed_high, TOLERANCE)
    out = {
        "candidates": int(outer.sum()),
        "candidates_1cm": int(candidates(speed_low, speed_high, 1e-2).sum()),
        "candidates_in_top5": int(outer[top].sum()),
        "probability_full": float(p_full[outer].sum()),      # upper bound without a cutoff
        "probability_top5": float(p_top[outer].sum()),       # upper bound under top-5 sampling
        "depends_on_speed": bool(at_low[top].any() != at_high[top].any()),
        "verified_token": None, "verified_rank": None, "probability_above": None,
    }
    if selected is not None:
        out.update(selected=int(selected), selected_rank=int(rank[selected]),
                   selected_is_candidate=bool(outer[selected]))

    def verified(j):
        out.update(verified_token=int(j), verified_rank=int(rank[j]),
                   probability_above=float(p_full[order[:rank[j] - 1]].sum()))

    if not outer.any():
        return {**out, "class": "vocabulary gap"}
    for j in top:
        if outer[j] and witness(j):
            verified(j)
            return {**out, "class": "native support"}
    if outer[top].any():
        return {**out, "class": "undetermined"}
    for j in [j for j in order[TOP_K:] if outer[j]][:MAX_TRIES]:
        if witness(j):
            verified(j)
            within = out["probability_above"] < NUCLEUS
            return {**out, "class": "truncation within nucleus" if within else "low probability"}
    return {**out, "class": "undetermined"}
