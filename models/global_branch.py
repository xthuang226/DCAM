import torch.nn as nn

class GlobalBranch(nn.Module):
    def __init__(self, input_channels=4, lstm_hidden=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_channels, 64, 8),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(64, 128, 8),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(128, 256, 8),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.MaxPool1d(4)
        )
        self.lstm = nn.LSTM(256, lstm_hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.attn = nn.MultiheadAttention(embed_dim=lstm_hidden * 2, num_heads=8, batch_first=True)

    def forward(self, x):
        x = self.conv(x)  # (N, 256, ~31)
        x = x.transpose(1, 2)  # (N, seq, 256)
        lstm_out, _ = self.lstm(x)
        attn_out, _ = self.attn(lstm_out, lstm_out, lstm_out)
        return attn_out.mean(dim=1)  # Global pooling