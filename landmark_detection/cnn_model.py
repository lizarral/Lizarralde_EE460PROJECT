"""
CNN that predicts 21 hand landmarks (42 features total) from an RGB hand crop
"""
# import PyTorch – useful for neural networks!
import torch
from torch import nn

# class that helps define my CNN, uses parent class from PyTorch!
class LandmarkCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # (1) first extract visual features + reduce image dimensions
        self.features = nn.Sequential(
            # ROUND 1: (3,128,128) ––> (16,64,64)
            nn.Conv2d(3, 16, kernel_size=3, padding=1), # (3,3,3) kernel
            nn.ReLU(),                     # ReLU
            nn.MaxPool2d(2),               # takes largest value from every 2x2 block

            # ROUND 2: (16,64,64) ––> (32,32,32)
            nn.Conv2d(16, 32, kernel_size=3, padding=1), # (3,3,3) kernel
            nn.ReLU(),                     # ReLU
            nn.MaxPool2d(2),               # takes largest value from every 2x2 block

            # ROUND 3: (32,32,32) ––> (64,16,16)
            nn.Conv2d(32, 64, kernel_size=3, padding=1), # (3,3,3) kernel
            nn.ReLU(),                     # ReLU
            nn.MaxPool2d(2),               # takes largest value from every 2x2 block

            # ROUND 4: (64,16,16) ––> (128,8,8)
            nn.Conv2d(64, 128, kernel_size=3, padding=1), # (3,3,3) kernel
            nn.ReLU(),                     # ReLU
            nn.MaxPool2d(2),               # takes largest value from every 2x2 block
        )

        # (2) predict coordinates from extracted features
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 128), # goes from 8192 to 128
            nn.ReLU(),
            nn.Dropout(0.2),             # dropout factor of 0.2
            nn.Linear(128, 42),          # goes from 128 to 42
        )

    def forward(self, images):
        features = self.features(images)       # apply rounds 1 thru 4 
        coordinates = self.regressor(features) # flatten and dropout
        return coordinates
