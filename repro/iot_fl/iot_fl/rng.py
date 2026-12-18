"""Per-seed random streams (IOT_PHASE2_PLAN §2). Every random choice in a run comes from one of these, so a seed
means the same run on any device. Stream ids are fixed; `root` = 1 matches iot_fl/root.py ROOT_STREAM."""
import numpy as np
import torch

STREAMS = {'partition': 0, 'root': 1, 'malicious': 2, 'minibatch': 3, 'attack': 4, 'init': 5, 'root_mb': 6}


def stream(seed, name, *sub):
    """numpy Generator for (seed, stream, *sub). `sub` gives sub-seeds, e.g. the Dirichlet redraw attempt."""
    return np.random.default_rng([int(seed), STREAMS[name], *[int(s) for s in sub]])


def torch_generator(seed, name='init'):
    """CPU torch.Generator for (seed, stream); model init is drawn on the CPU and then moved to the run device."""
    g = torch.Generator(device='cpu')
    g.manual_seed(int(np.random.SeedSequence([int(seed), STREAMS[name]]).generate_state(1, dtype=np.uint64)[0]) >> 1)
    return g
