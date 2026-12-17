"""Compact DnCNN that predicts the noise residual."""
import torch.nn as nn


class DnCNN(nn.Module):
    def __init__(self, depth=17, channels=48, image_channels=3):
        super().__init__()
        if depth < 3:
            raise ValueError("depth must be at least 3")
        layers = [nn.Conv2d(image_channels, channels, 3, padding=1, bias=True), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers.extend([
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            ])
        layers.append(nn.Conv2d(channels, image_channels, 3, padding=1, bias=False))
        self.noise_net = nn.Sequential(*layers)

    def forward(self, noisy):
        return self.noise_net(noisy)

    def denoise(self, noisy):
        return (noisy - self(noisy)).clamp(0.0, 1.0)
