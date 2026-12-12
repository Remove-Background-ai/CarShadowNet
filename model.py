"""U-Net that predicts a car's ground shadow matte from its cut-out matte.

Input : (B, 1, H, W) car matte in [0, 1]    H and W divisible by 2 ** (len(channels) - 1)
Output: (B, 1, H, W) shadow matte in [0, 1] (sigmoid already applied)

With the default channels (16, 32, 64, 128, 256) the model has about 1.94M parameters.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Sequential):
    def __init__(self, cin: int, cout: int):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


class Up(nn.Module):
    def __init__(self, cin: int, cout: int, mode: str):
        super().__init__()
        if mode == "transpose":
            self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        elif mode == "bilinear":
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(cin, cout, 1),
            )
        else:
            raise ValueError(f"upsample must be 'transpose' or 'bilinear', got {mode!r}")
        self.conv = DoubleConv(2 * cout, cout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.conv(torch.cat([self.up(x), skip], dim=1))


class ShadowUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        channels=(16, 32, 64, 128, 256),
        upsample: str = "transpose",
    ):
        super().__init__()
        channels = list(channels)
        self.downs = nn.ModuleList()
        cin = in_channels
        for c in channels:
            self.downs.append(DoubleConv(cin, c))
            cin = c
        self.ups = nn.ModuleList(
            Up(channels[i + 1], channels[i], upsample) for i in reversed(range(len(channels) - 1))
        )
        self.head = nn.Conv2d(channels[0], out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, down in enumerate(self.downs):
            if i:
                x = F.max_pool2d(x, 2)
            x = down(x)
            skips.append(x)
        skips.pop()  # the bottleneck output is not a skip connection
        for up in self.ups:
            x = up(x, skips.pop())
        # Head and sigmoid in float32 so the 16-bit targets keep their precision under AMP.
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.sigmoid(self.head(x.float()))

    @classmethod
    def from_checkpoint(cls, path, map_location="cpu") -> "ShadowUNet":
        """Load best.pt / last.pt written by train.py, ready for inference."""
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        model = cls(**ckpt["model_kwargs"])
        model.load_state_dict(ckpt["model"])
        return model.eval()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    m = ShadowUNet()
    print(f"{count_parameters(m):,} parameters")
    print(m(torch.rand(1, 1, 512, 512)).shape)
