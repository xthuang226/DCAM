import numpy as np
import torch

BASE2IDX = {'A': 0, 'C': 1, 'G': 2, 'T': 3}

def seq_to_onehot(seq: str) -> torch.Tensor:
    onehot = np.zeros((4, len(seq)), dtype=np.float32)
    for i, base in enumerate(seq):
        if base in BASE2IDX:
            onehot[BASE2IDX[base], i] = 1.0
    return torch.from_numpy(onehot)

def seq_to_kmers(seq: str, k=6, step=1):
    kmers = [seq[i:i+k] for i in range(0, len(seq) - k + 1, step)]
    return kmers