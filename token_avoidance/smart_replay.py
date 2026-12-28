"""Recover the choices of SMART from stored trajectories (needs PyTorch and a SMART or CAT-K checkout).

A stored rollout holds positions, but not the scores of the motions that were not drawn. Replay replaces the sampling
function of the decoder. At every step it returns the token whose waypoints match the stored positions, for every road
user, so nothing is sampled and the model sees the same past as in the original run. For the followers it keeps the
scores and the waypoints of the whole vocabulary.

In the CAT-K code base (https://github.com/NVlabs/catk) the function is `sample_next_token_traj`, which the agent
decoder imports by name:

    import src.smart.modules.agent_decoder as decoder

    replay = Replay(trajectories, followers)              # [agent, 24, 2] stored positions, rows of the followers
    original, decoder.sample_next_token_traj = decoder.sample_next_token_traj, replay
    try:
        model.encoder.inference(map_tokens, agent_tokens, sampling_scheme)
    finally:
        decoder.sample_next_token_traj = original
    replay.check()
    result = rollout.score(leader, follower, heading, leader_size, follower_size, replay.choices(i))

Run the replay in the same batches as the original simulation: the scores depend on the batch in the last digits.
"""
import torch

from .recoverability import DECISIONS
from .rollout import Choice

MATCH = 2e-4       # m, largest difference between a stored position and the waypoint of its token


def waypoints_of(local, position, heading):
    """World positions of all tokens after 0.2 and 0.4 s: [agent, token, 2, 2].

    local [agent, token, 3, 4, 2] holds the box corners at 0, 0.2 and 0.4 s in the frame of the vehicle.
    """
    cos, sin = heading.cos(), heading.sin()
    rotation = torch.stack((torch.stack((cos, sin), -1), torch.stack((-sin, cos), -1)), -2)     # row vectors
    corners = local[:, :, 1:]
    world = torch.bmm(corners.reshape(len(local), -1, 2), rotation) + position[:, None]
    return world.view(corners.shape).mean(3)


class Replay:
    def __init__(self, trajectories, followers):
        self.stored = torch.as_tensor(trajectories)
        self.followers = torch.as_tensor(followers)
        self.step, self.kept, self.problems = 0, {}, []

    def __call__(self, *, token_traj_all, next_token_logits, pos_now, head_now, **unused):
        k = self.step
        waypoints = waypoints_of(token_traj_all, pos_now, head_now)
        target = self.stored[:, 2 * k:2 * k + 2].to(waypoints)
        distance = (waypoints - target[:, None]).abs().amax((2, 3))
        nearest, tokens = distance.min(1)
        matches = (distance <= MATCH).sum(1)
        if (matches != 1).any():
            self.problems.append((k, int((matches == 0).sum()), int((matches > 1).sum()), float(nearest.max())))
        if k in DECISIONS:
            f = self.followers.to(tokens.device)
            finite = torch.isfinite(next_token_logits[f]) & torch.isfinite(waypoints[f]).all(-1).all(-1)
            self.kept[k] = [x.cpu().numpy() for x in (waypoints[f].double(), next_token_logits[f].double(),
                                                      pos_now[f].double(), tokens[f], finite)]
        self.step += 1
        return tokens, token_traj_all[torch.arange(len(tokens), device=tokens.device), tokens]

    def check(self):
        """Raise if a road user had no token, or more than one, that matches its stored positions."""
        if self.problems:
            raise RuntimeError(f"tokens not recovered (step, none, several, largest distance in m): {self.problems}")

    def choices(self, i):
        """Choices of follower i for rollout.score, one per decision."""
        out = {}
        for k, (waypoints, logits, position, tokens, finite) in self.kept.items():
            out[k] = Choice(waypoints[i], logits[i], position[i], int(tokens[i]), finite[i])
        return out
