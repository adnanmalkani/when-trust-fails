"""FashionMNIST loading and the FLTrust client/root partition.

Port of assign_data() in fltrust/test_byz_p.py:104-177. References below are to that file.
"""
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import FashionMNIST

NUM_LABELS = 10


def load_fmnist(data_root):
    """Return (X_train, y_train, X_test, y_test) as tensors.

    Matches the demo transform (test_byz_p.py:96-97): uint8 HWC -> float32 CHW / 255, no mean/std
    normalisation. Labels are int64 (CrossEntropyLoss needs long; the demo used float32).
    """
    root = Path(data_root)
    train = FashionMNIST(root, train=True, download=True)
    test = FashionMNIST(root, train=False, download=True)
    X_train = train.data.float().div(255).unsqueeze(1)  # (60000, 1, 28, 28)
    X_test = test.data.float().div(255).unsqueeze(1)    # (10000, 1, 28, 28)
    return X_train, train.targets.long(), X_test, test.targets.long()


def root_class_quota(server_pc, p, num_labels=NUM_LABELS):
    """Per-class root-set sizes, exactly as samp_dis in test_byz_p.py:116-131."""
    samp_dis = [0] * num_labels
    num1 = int(server_pc * p)
    samp_dis[1] = num1
    average_num = (server_pc - num1) / (num_labels - 1)
    resid = average_num - np.floor(average_num)
    sum_res = 0.0
    # Same loop as the demo: range(num_labels - 1) skips label 1 and never reaches the last label,
    # which then takes the remainder.
    for other_num in range(num_labels - 1):
        if other_num == 1:
            continue
        samp_dis[other_num] = int(average_num)
        sum_res += resid
        if sum_res >= 1.0:
            samp_dis[other_num] += 1
            sum_res -= 1
    samp_dis[num_labels - 1] = server_pc - int(np.sum(samp_dis[:num_labels - 1]))
    return samp_dis


def _uniform_root(labels, server_pc, p, rng, num_labels=NUM_LABELS):
    """Paper root sampling (NDSS'21 Sec. VI-A, 'Root dataset').

    Case I (p == 1/num_labels): server_pc examples uniformly at random from the whole training set.
    Case II (otherwise): int(server_pc * p) uniformly from class 1, the rest uniformly from all other classes.
    """
    n = len(labels)
    if np.isclose(p, 1.0 / num_labels):
        return rng.choice(n, size=server_pc, replace=False)
    num1 = int(server_pc * p)
    class1 = np.flatnonzero(labels == 1)
    others = np.flatnonzero(labels != 1)
    return np.concatenate([rng.choice(class1, size=num1, replace=False),
                           rng.choice(others, size=server_pc - num1, replace=False)])


def assign_data(labels, bias, num_workers, server_pc, p, root_sampling, rng, num_labels=NUM_LABELS):
    """Split training indices into a root set and per-client index arrays.

    labels: int array of training labels (len 60000).
    root_sampling: 'stratified' = demo (first samp_dis[y] examples of each class in shuffled order);
                   'uniform'    = paper Case I / Case II (see _uniform_root).
    Returns (root_idx, client_idx list, client_group list). Client order is permuted as in the demo (:171-174),
    so the first nbyz clients (the malicious ones) fall in random groups.
    """
    if num_workers % num_labels != 0:
        raise ValueError('nworkers must be divisible by {} (test_byz_p.py:107)'.format(num_labels))
    labels = np.asarray(labels)
    other_group_size = (1 - bias) / (num_labels - 1)
    worker_per_group = num_workers // num_labels

    # The demo shuffles the training set once via the MXNet DataLoader (:98); we shuffle with the seeded rng.
    order = rng.permutation(len(labels))

    if root_sampling == 'stratified':
        samp_dis = root_class_quota(server_pc, p, num_labels)
        root_set = None
    elif root_sampling == 'uniform':
        root_set = set(_uniform_root(labels, server_pc, p, rng, num_labels).tolist())
    else:
        raise ValueError(root_sampling)

    server_counter = [0] * num_labels
    root_idx = []
    worker_lists = [[] for _ in range(num_workers)]
    worker_group = [g for g in range(num_labels) for _ in range(worker_per_group)]

    for idx in order:
        y = int(labels[idx])
        # group draw, consumed for every example as in the demo (:143-152)
        upper_bound = y * (1. - bias) / (num_labels - 1) + bias
        lower_bound = y * (1. - bias) / (num_labels - 1)
        rd = rng.random_sample()
        if rd > upper_bound:
            group = int(np.floor((rd - upper_bound) / other_group_size) + y + 1)
        elif rd < lower_bound:
            group = int(np.floor(rd / other_group_size))
        else:
            group = y

        if root_set is None:
            to_server = server_counter[y] < samp_dis[y]   # :154
        else:
            to_server = idx in root_set
        if to_server:
            root_idx.append(idx)
            server_counter[y] += 1
        else:
            rd = rng.random_sample()                      # :159-162
            selected_worker = int(group * worker_per_group + int(np.floor(rd * worker_per_group)))
            worker_lists[selected_worker].append(idx)

    perm = np.random.RandomState(rng.randint(2**31 - 1)).permutation(num_workers)  # :172 (seeded, never -1)
    client_idx = [np.asarray(worker_lists[i], dtype=np.int64) for i in perm]
    client_group = [worker_group[i] for i in perm]
    return np.asarray(root_idx, dtype=np.int64), client_idx, client_group
