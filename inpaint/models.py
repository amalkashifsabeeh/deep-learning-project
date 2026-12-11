"""A small convolutional autoencoder for inpainting, with a bottleneck I can change the size of."""
import torch
import torch.nn as nn


class InpaintAE(nn.Module):
    """The input is the corrupted image plus the mask as a second channel.

    The image goes from 28x28 down to 14, 7 and 4, then is flattened into a latent vector,
    and the decoder mirrors the encoder back up. The output is between 0 and 1.
    """

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = latent_dim  # the bottleneck size; I want to vary it later
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 16, 3, stride=2, padding=1), nn.ReLU(),    # 14x14
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),   # 7x7
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),   # 4x4
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, latent_dim),  # the bottleneck: everything the decoder knows comes through here
        )
        self.decoder_fc = nn.Sequential(nn.Linear(latent_dim, 64 * 4 * 4), nn.ReLU())
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=0), nn.ReLU(),   # 7x7
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),   # 14x14
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1),                # 28x28
            nn.Sigmoid(),  # pixels are between 0 and 1, so the output is too
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x has shape (B, 1, 28, 28). mask has the same shape, as floats, with 1 meaning missing."""
        # I zero out the hole pixels so the model never sees what was there, whatever x holds in the hole
        corrupted = x * (1.0 - mask)
        # the mask goes in as a second channel, so a hole is not confused with a real black pixel
        z = self.encoder(torch.cat([corrupted, mask], dim=1))
        h = self.decoder_fc(z).view(-1, 64, 4, 4)
        return self.decoder(h)

    @torch.no_grad()
    def inpaint(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The prediction with the visible pixels pasted back in. This is the version I evaluate."""
        out = self.forward(x, mask)
        return mask * out + (1.0 - mask) * x


def inpaint_loss(out: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, w_visible: float = 0.1):
    """MSE on the hole pixels, which is what I care about, plus a small weight on the visible pixels."""
    sq = (out - target) ** 2
    # clamp(min=1) avoids dividing by zero when a mask has no hole pixels (or no visible ones)
    hole = (sq * mask).sum() / mask.sum().clamp(min=1.0)
    vis = (sq * (1 - mask)).sum() / (1 - mask).sum().clamp(min=1.0)
    return hole + w_visible * vis, hole.detach()


class InpaintUNet(nn.Module):
    """The same network as InpaintAE, but with skip connections from the encoder to the decoder.

    The skips let the decoder copy fine detail from the visible pixels, so the bottleneck does not have to carry
    everything. I use it to see how much the 64-number bottleneck holds the results back. It is used the same way as InpaintAE.
    """

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        self.e1 = nn.Sequential(nn.Conv2d(2, 16, 3, stride=2, padding=1), nn.ReLU())    # 14x14
        self.e2 = nn.Sequential(nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU())   # 7x7
        self.e3 = nn.Sequential(nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU())   # 4x4
        self.to_z = nn.Linear(64 * 4 * 4, latent_dim)
        self.from_z = nn.Sequential(nn.Linear(latent_dim, 64 * 4 * 4), nn.ReLU())
        self.d1 = nn.Sequential(nn.ConvTranspose2d(64 + 64, 32, 3, stride=2, padding=1, output_padding=0), nn.ReLU())   # 7x7
        self.d2 = nn.Sequential(nn.ConvTranspose2d(32 + 32, 16, 3, stride=2, padding=1, output_padding=1), nn.ReLU())   # 14x14
        self.d3 = nn.Sequential(nn.ConvTranspose2d(16 + 16, 1, 3, stride=2, padding=1, output_padding=1), nn.Sigmoid())  # 28x28

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        corrupted = x * (1.0 - mask)  # I zero the hole, like in InpaintAE
        a1 = self.e1(torch.cat([corrupted, mask], dim=1))
        a2 = self.e2(a1)
        a3 = self.e3(a2)
        h = self.from_z(self.to_z(a3.flatten(1))).view(-1, 64, 4, 4)
        # I give each decoder layer the encoder output of the same size, next to what comes up from the bottleneck
        h = self.d1(torch.cat([h, a3], dim=1))
        h = self.d2(torch.cat([h, a2], dim=1))
        return self.d3(torch.cat([h, a1], dim=1))

    @torch.no_grad()
    def inpaint(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out = self.forward(x, mask)
        return mask * out + (1.0 - mask) * x


# so train.py and evaluate.py can pick the network by name
ARCHS = {"ae": InpaintAE, "unet": InpaintUNet}
