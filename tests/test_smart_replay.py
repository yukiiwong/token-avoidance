"""The replay finds the stored tokens and keeps the scores of the followers. Skipped without PyTorch."""
import math

import numpy as np

try:
    import torch
except ImportError:
    torch = None


def test_replay_recovers_tokens():
    if torch is None:
        print("PyTorch is not installed, skipped")
        return
    from token_avoidance.smart_replay import Replay, waypoints_of

    gen = torch.Generator().manual_seed(1)
    agents, tokens = 3, 50
    centre = torch.cumsum(torch.rand(agents, tokens, 3, 2, generator=gen), 2)
    box = torch.tensor([[2.0, 1.0], [2.0, -1.0], [-2.0, -1.0], [-2.0, 1.0]])
    local = centre[:, :, :, None] + box
    position, heading = torch.zeros(agents, 2), torch.tensor([0.0, 0.5, -2.0])
    chosen, stored, logits = [], [], []
    pos = position
    for _ in range(12):
        pick = torch.randint(tokens, (agents,), generator=gen)
        world = waypoints_of(local, pos, heading)[torch.arange(agents), pick]
        chosen.append(pick), stored.append(world), logits.append(torch.rand(agents, tokens, generator=gen))
        pos = world[:, -1]
    # direct check of the transformation for one waypoint
    c, s = math.cos(0.5), math.sin(0.5)
    x, y = centre[1, chosen[0][1], 1].tolist()
    np.testing.assert_allclose(stored[0][1, 0].numpy(), [c * x - s * y, s * x + c * y], atol=1e-5)

    replay = Replay(torch.cat(stored, 1).numpy(), [2, 0])
    pos = position
    for k in range(12):
        picked, motion = replay(token_traj_all=local, next_token_logits=logits[k], pos_now=pos, head_now=heading,
                                sampling_scheme=None)
        assert torch.equal(picked, chosen[k]) and torch.equal(motion, local[torch.arange(agents), chosen[k]])
        pos = stored[k][:, -1]
    replay.check()
    choice = replay.choices(0)[3]
    assert choice.selected == int(chosen[3][2]) and choice.waypoints.shape == (tokens, 2, 2)
    np.testing.assert_allclose(choice.logits, logits[3][2].numpy())
    np.testing.assert_allclose(choice.position, stored[2][2, -1].numpy())
