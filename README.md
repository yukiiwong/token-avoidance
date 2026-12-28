# Token avoidance

Tools to find out why a simulated vehicle runs into the vehicle ahead when motions are drawn from a fixed vocabulary, as in SMART: did the simulator pick the wrong motion, or was there no motion left that avoids contact?

At every decision the code asks two questions. Can the follower still avoid contact by braking within given limits? If so, which motions (tokens) of the vocabulary keep that option open, and can the sampler draw one of them?

## Quick start without data

```
pip install numpy scipy
python -m token_avoidance demo
```

The demo simulates two followers behind a braking leader and prints the diagnosis. One aims at 40 % of the braking of the Intelligent Driver Model (IDM) and mostly loses the ability to avoid contact. The other aims at the full IDM command and keeps it. It takes about half a minute.

## Use with your own rollouts

```
python -m token_avoidance score rollouts.npz --out results.json
```

Positions are in m, every 0.2 s from 0 to 4.8 s. Decision *k* = 3, …, 11 is taken at 0.4 *k* s, which is sample 2 *k*. `rollouts.npz` holds these arrays:

| array | shape | content |
|---|---|---|
| `leader`, `follower` | (R, 25, 2) | positions of the vehicle centres |
| `heading` | (R,) | heading of the leader at the start, in rad |
| `leader_size`, `follower_size` | (R, 2) | length and width |
| `pair` | (R,) | optional label of the leader-follower pair; rollouts of a pair are kept together in the bootstrap |
| `waypoints` | (R, 9, V, 2, 2) | optional, positions that each of the V tokens leads to after 0.2 and 0.4 s |
| `logits` | (R, 9, V) | scores of the tokens before any cutoff, needed with `waypoints` |
| `selected` | (R, 9) | optional, token that was drawn |

Without `waypoints` and `logits` the support classes are left out. `--brake` and `--accel` change the limits of the follower (3 and 1 m/s²). For many rollouts with a large vocabulary, call `token_avoidance.rollout.score` for one rollout at a time instead of writing all scores to a file.

## What is computed

**Status of the follower** (`recoverability.py`, `kinematics.py`). The positions of the last 1.2 s do not fix the speed, so the code computes all speeds that are compatible with them and with the limits. The state is

- R, recoverable: braking avoids contact until 4.8 s from every compatible speed,
- M, mixed: from some of them,
- U, unrecoverable: from none,
- X, not assessable: no compatible speed, no gap, or too far to the side.

A rollout that is recoverable at 1.2 s loses recoverability when its first departure from R leads to M (partial loss) or U (complete loss).

**Support classes** (`support.py`, `witness.py`). A token has to pass necessary checks first. A linear program then searches a trajectory that passes through both waypoints and avoids contact, and a separate calculation verifies it. The first class that applies is assigned:

| class | meaning |
|---|---|
| vocabulary gap | no token of the vocabulary passes the checks |
| native support | one of the five most likely tokens is verified |
| truncation within nucleus | only tokens outside the top five are verified; nucleus sampling with *p* = 0.95 would keep one |
| low probability | only tokens outside the top five are verified, and nucleus sampling would drop them |
| undetermined | tokens pass the checks, but none is verified |

**Comparison with a car-following rule** (`idm.py`). The IDM takes over at 1.2 s with the same history and the same leader path.

**Braking** (`rollout.py`). Deceleration of the follower over 0.4 s, next to the IDM command and to the constant deceleration that would match the speed of the leader within the gap.

**Shares and intervals** (`summary.py`). Pooled shares with 95 % percentile intervals from 2,000 bootstrap draws of leader-follower pairs.

## Use with SMART

Stored trajectories do not contain the scores of the motions that were not drawn. `smart_replay.py` recovers them: it takes the place of the sampling function in the CAT-K code base, forces every road user to repeat its stored motions, and keeps the scores and waypoints of the followers. Its docstring shows the call.

## Relation to the study

The code accompanies the manuscript "How token-based traffic simulators lose the ability to avoid collisions".

It was run on the 8,256 development rollouts of the study (four SMART models, 258 leader-follower pairs, eight draws). For every rollout it returns the same status, loss, support class, candidate tokens, probabilities and IDM trajectory as the study: 3,267 rollouts are recoverable at 1.2 s, and 293 of them lose recoverability. One detail differs. For the IDM command in the braking comparison the study took the first position from the recording, and this code takes it from the simulator. Single commands change by up to 0.56 m/s², the medians per margin band by at most about 0.01 m/s².

The scripts for the further models (CAT-K, continued behaviour cloning, SceneStreamer) and for the figures are not part of this repository.

## Tests

```
python tests/run.py                       # all tests, about 15 seconds
python tests/run.py test_kinematics.py    # one file
```

The tests need no data. They compare the speed intervals, margins and trajectories with direct calculations and check the diagnosis on synthetic followers with a known answer. `pytest` works as well.

## Not included

The inD recordings (available from [their provider](https://levelxdata.com/ind-dataset/) under its own terms), trained models, simulated trajectories, and the code of SMART, CAT-K and SceneStreamer.

## Licence

MIT, see [LICENSE](LICENSE).
