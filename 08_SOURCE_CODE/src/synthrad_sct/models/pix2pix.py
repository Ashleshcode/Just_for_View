"""Pix2Pix conditional GAN container."""

from __future__ import annotations

from torch import nn

from synthrad_sct.models.patchgan import PatchDiscriminator
from synthrad_sct.models.unet import UNetGenerator, summarize_model


class Pix2Pix(nn.Module):
    def __init__(
        self,
        input_channels: int = 1,
        output_channels: int = 1,
        base_channels: int = 64,
        num_downs: int = 8,
        discriminator_layers: int = 3,
        adversarial_training: bool = True,
    ):
        super().__init__()
        self.adversarial_training = bool(adversarial_training)
        self.generator = UNetGenerator(
            input_channels, output_channels, base_channels, num_downs=num_downs
        )
        if self.adversarial_training:
            self.discriminator = PatchDiscriminator(
                input_channels, base_channels, n_layers=discriminator_layers
            )
        else:
            # Generator-only mode: no PatchGAN parameters or optimizer.
            self.discriminator = None

    def forward(self, mr):
        """Generator-only forward for inference."""
        return self.generator(mr)

    def summary(self, image_size: int = 256) -> dict:
        in_ch = int(self.generator.in_channels)
        out: dict = {
            "adversarial_training": self.adversarial_training,
            "generator": summarize_model(
                self.generator, (1, in_ch, image_size, image_size)
            ),
        }
        if self.discriminator is not None:
            # Conditional PatchGAN concat(MRI, CT); CT remains 1-channel in current design.
            d_in = in_ch + int(self.generator.out_channels)
            out["discriminator"] = summarize_model(
                self.discriminator, (1, d_in, image_size, image_size)
            )
        else:
            out["discriminator"] = None
        return out
