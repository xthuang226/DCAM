import torch.nn as nn

class Classifier(nn.Module):
    def __init__(self, input_dim=1024, num_classes=919):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.net(x)