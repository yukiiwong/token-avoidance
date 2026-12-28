"""python -m token_avoidance demo                                   synthetic followers, no data needed
python -m token_avoidance score rollouts.npz --out results.json    your own rollouts, see README"""
import argparse
import json

import numpy as np

from . import synthetic
from .recoverability import DECISIONS, Limits
from .rollout import Choice, score
from .summary import summarize


def percent(x):
    if not x or x["share"] is None:
        return "none"
    low, high = x["interval"]
    return f"{100 * x['share']:5.1f} %  [{100 * low:.1f}, {100 * high:.1f}]  ({x['count']} of {x['of']})"


def show(title, table):
    print(f"\n{title}")
    print(f"  recoverable at 1.2 s        {percent(table['recoverable at 1.2 s'])}")
    print(f"  lost later                  {percent(table['lost later'])}")
    print("  IDM stays recoverable       {} of {}".format(*table["idm stays recoverable"]))
    if table["before_loss"]:
        print("  decision before a loss")
        for name, value in table["before_loss"].items():
            print(f"    {name:26s}{percent(value)}")
    print("  moving followers, median deceleration in m/s^2 (simulated, required, IDM)")
    for name, band in table["braking"].items():
        if band["steps"]:
            print(f"    margin {name:19s}{band['deceleration']:5.2f} {band['required']:5.2f} {band['idm']:5.2f}"
                  f"   {band['steps']} steps")


def demo(args):
    vocab = synthetic.vocabulary()
    for title, response in (("Follower that aims at 40 % of the IDM command", 0.4),
                            ("Follower that aims at the IDM command", 1.0)):
        rng = np.random.default_rng(args.seed)
        results = [score(**synthetic.simulate(response, rng, vocab)) for _ in range(args.rollouts)]
        show(title, summarize(list(range(args.rollouts)), results))


def score_file(args):
    with np.load(args.rollouts, allow_pickle=False) as f:
        data = {key: f[key] for key in f.files}
    n = len(data["leader"])
    limits = Limits(args.brake, args.accel)
    results = []
    for i in range(n):
        choices = None
        if "logits" in data:
            choices = {k: Choice(data["waypoints"][i, j], data["logits"][i, j], data["follower"][i, 2 * k],
                                 int(data["selected"][i, j]) if "selected" in data else None)
                       for j, k in enumerate(DECISIONS)}
        results.append(score(data["leader"][i], data["follower"][i], float(data["heading"][i]), data["leader_size"][i],
                             data["follower_size"][i], choices, limits))
    pairs = data["pair"].tolist() if "pair" in data else list(range(n))
    table = summarize(pairs, results)
    show(args.rollouts, table)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"limits": limits._asdict(), "summary": table, "rollouts": results}, f, indent=1)


def main():
    parser = argparse.ArgumentParser(prog="token_avoidance", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("demo")
    p.add_argument("--rollouts", type=int, default=100)
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(run=demo)
    p = commands.add_parser("score")
    p.add_argument("rollouts")
    p.add_argument("--out", required=True)
    p.add_argument("--brake", type=float, default=3.0, help="largest braking of the follower in m/s^2")
    p.add_argument("--accel", type=float, default=1.0, help="largest acceleration of the follower in m/s^2")
    p.set_defaults(run=score_file)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
