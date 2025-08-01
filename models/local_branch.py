import torch.nn as nn
from utils.dna2vec_loader import load_dna2vec_model
import numpy as np

class LocalBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.dna2vec = load_dna2vec_model()
        embed_dim = 100  # 官方模型维度
        vocab_size = 4**6  # k=6 的所有可能k-mer数

        # 构建嵌入矩阵（按索引顺序）
        kmers = [''.join(seq) for seq in itertools.product('ACGT', repeat=6)]
        embedding_matrix = np.zeros((vocab_size, embed_dim), dtype=np.float32)
        for idx, kmer in enumerate(kmers):
            embedding_matrix[idx] = self.dna2vec.vector(kmer)

        self.embedding = nn.Embedding.from_pretrained(
            torch.from_numpy(embedding_matrix),
            freeze=True  # 不微调
        )

        self.conv = nn.Sequential(
            nn.Conv1d(embed_dim, 320, 8),
            nn.BatchNorm1d(320),
            nn.ReLU(),
            nn.Conv1d(320, 480, 10),
            nn.BatchNorm1d(480),
            nn.ReLU()
        )

    def forward(self, x):
        # x: (N, seq_len)
        x = self.embedding(x).transpose(1, 2)  # (N, embed_dim, seq_len)
        x = self.conv(x)
        return x.mean(dim=2)  # Global avg pooling