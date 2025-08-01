import itertools
import torch
from torch.utils.data import Dataset
import numpy as np

# 构建k=6的索引映射
KMER_LIST = [''.join(k) for k in itertools.product('ACGT', repeat=6)]
KMER_TO_IDX = {kmer: idx for idx, kmer in enumerate(KMER_LIST)}

class DeepSEADataset(Dataset):
    def __init__(self, X_path, y_path):
        self.X = np.memmap(X_path, dtype=np.uint8, mode='r', shape=(-1, 1000, 4))
        self.y = np.memmap(y_path, dtype=np.uint8, mode='r', shape=(-1, 919))

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        # Global input: (4, 1000)
        x_global = self.X[idx].astype(np.float32).transpose(1, 0)
        x_global = torch.from_numpy(x_global)

        # Local input: k-mer indices
        seq = ''.join(['ACGT'[np.argmax(base)] for base in self.X[idx]])
        kmers = [seq[i:i+6] for i in range(len(seq) - 6 + 1)]
        x_local = torch.tensor([KMER_TO_IDX[k] for k in kmers], dtype=torch.long)

        y = torch.from_numpy(self.y[idx].astype(np.float32))
        return x_global, x_local, y