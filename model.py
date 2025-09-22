# model.py
import torch, torch.nn as nn, torch.nn.functional as F

class VAE(nn.Module):
    def __init__(self, z_dim: int = 16):
        super().__init__()
        # Encoder: 1×128×128 -> 256×8×8 -> μ, logσ²
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(True),  # 64×64
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(True), # 32×32
            nn.Conv2d(64,128, 4, 2, 1), nn.ReLU(True), # 16×16
            nn.Conv2d(128,256,4, 2, 1), nn.ReLU(True), #  8×8
        )
        self.fc_mu   = nn.Linear(256*8*8, z_dim)
        self.fc_logv = nn.Linear(256*8*8, z_dim)

        # Decoder: z -> 256×8×8 -> 1×128×128
        self.fc_dec = nn.Linear(z_dim, 256*8*8)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(256,128,4,2,1), nn.ReLU(True), # 16×16
            nn.ConvTranspose2d(128, 64,4,2,1), nn.ReLU(True), # 32×32
            nn.ConvTranspose2d(64,  32,4,2,1), nn.ReLU(True), # 64×64
            nn.ConvTranspose2d(32,   1,4,2,1), nn.Sigmoid(),  # 128×128, [0,1]
        )

    def encode(self, x):
        h = self.enc(x).flatten(1)
        return self.fc_mu(h), self.fc_logv(h)

    def reparam(self, mu, logv):
        std = (0.5*logv).exp()
        eps = torch.randn_like(std)
        return mu + eps*std

    def decode(self, z):
        h = self.fc_dec(z).view(-1, 256, 8, 8)
        return self.dec(h)

    def forward(self,
