"""Pool scored rollouts. Intervals resample leader-follower pairs and keep all rollouts of a pair together."""
from collections import Counter

import numpy as np

from .support import CLASSES

RESAMPLES = 2000
MARGIN_BANDS = ((0.0, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, np.inf))
MOVING = 1.0       # m/s


def share(pairs, hit, seed=0, resamples=RESAMPLES):
    """Pooled share of `hit` with a 95 % percentile interval. pairs holds one pair label per rollout."""
    if len(pairs) == 0:
        return {"count": 0, "of": 0, "share": None, "interval": None}
    labels = {p: i for i, p in enumerate(sorted(set(pairs)))}
    index = np.array([labels[p] for p in pairs])
    of = np.bincount(index, minlength=len(labels)).astype(float)
    count = np.bincount(index, weights=np.asarray(hit, dtype=float), minlength=len(labels))
    draws = np.random.default_rng(seed).integers(0, len(labels), size=(resamples, len(labels)))
    ratio = count[draws].sum(axis=1) / of[draws].sum(axis=1)
    return {"count": int(count.sum()), "of": int(of.sum()), "share": float(count.sum() / of.sum()),
            "interval": [float(np.percentile(ratio, q)) for q in (2.5, 97.5)]}


def summarize(pairs, results, seed=0):
    """Main table: how many rollouts start recoverable, how many of them lose it, and what was on offer before."""
    p1 = [(p, r) for p, r in zip(pairs, results) if r["in_p1"]]
    lost = [(p, r) for p, r in p1 if r["loss"]]
    out = {"rollouts": len(results), "status at 1.2 s": dict(Counter(r["status"][0] for r in results)),
           "recoverable at 1.2 s": share(pairs, [r["in_p1"] for r in results], seed),
           "lost later": share([p for p, _ in p1], [r["loss"] is not None for _, r in p1], seed),
           "partial losses": sum(r["loss"]["partial"] for _, r in lost),
           "overlap after a loss": sum(r["overlap"] is not None for _, r in lost)}
    for name, rows in (("first_decision", p1), ("before_loss", lost)):
        rows = [(p, r[name]["class"]) for p, r in rows if name in r]
        out[name] = {c: share([p for p, _ in rows], [x == c for _, x in rows], seed) for c in CLASSES} if rows else {}
    out["idm stays recoverable"] = [sum(all(set(f["statuses"]) == {"R"} for f in r["idm"].values()) for _, r in p1),
                                    len(p1)]
    out["braking"] = braking_by_margin(results)
    return out


def braking_by_margin(results, moving=MOVING):
    """Medians per margin band for followers that move at 1 m/s or more."""
    steps = [s for r in results for s in r.get("braking", ()) if s["speed"] >= moving]
    out = {}
    for low, high in MARGIN_BANDS:
        band = [s for s in steps if low <= s["margin"] < high]
        name = f"{low:g} to {high:g} m" if np.isfinite(high) else f"{low:g} m or more"
        out[name] = {"steps": len(band), **{key: float(np.median([s[key] for s in band])) if band else None
                                            for key in ("deceleration", "required", "idm")}}
    return out
