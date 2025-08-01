import torch
import torch.nn as nn

class ChannelAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(in_channels, in_channels // 8),
            nn.ReLU(),
            nn.Linear(in_channels // 8, in_channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        w = self.mlp(x).unsqueeze(2)
        return x * w

class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(2, 1, kernel_size=7, padding=3)

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        maxx = torch.max(x, dim=1, keepdim=True)[0]
        y = torch.cat([avg, maxx], dim=1)
        return x * torch.sigmoid(self.conv(y))

class FusionModule(nn.Module):
    def __init__(self, global_dim, local_dim, out_dim=1024):
        super().__init__()
        self.fc_global = nn.Linear(global_dim, out_dim // 2)
        self.fc_local = nn.Linear(local_dim, out_dim // 2)
        self.ca = ChannelAttention(out_dim)
        self.sa = SpatialAttention()

    def forward(self, g, l):
        g = self.fc_global(g)
        l = self.fc_local(l)
        x = torch.cat([g, l], dim=1).unsqueeze(2)
        x = self.ca(x)
        x = self.sa(x)
        return x.squeeze(2)