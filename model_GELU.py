import torch
from torch import nn

class BuildingBlock(nn.Module):
    """Two 3x3 convolutions. ``use_residual`` toggles the skip connection.
    Channels and spatial size are preserved, so the identity shortcut matches
    the block output exactly and ``out += identity`` needs no projection.
    """

    def __init__(self, channels: int, use_residual: bool, use_bn: bool = True):
        super().__init__()
        self.use_residual = use_residual
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=not use_bn)
        self.bn1 = nn.BatchNorm2d(channels) if use_bn else nn.Identity()
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=not use_bn)
        self.bn2 = nn.BatchNorm2d(channels) if use_bn else nn.Identity()
        self.relu = nn.GELU() # nn.ReLU(inplace=True) -> nn.GELU()
    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.use_residual:
            out = out + identity
        out = self.relu(out)
        return out

class ConfigurableNet(nn.Module):

    """A network whose depth is configurable, stacking ``BuildingBlock``.
    Parameters
    ----------
    depth : int
        Number of ``BuildingBlock`` modules stacked in the trunk. Each block
        contains two convolutional layers, so the effective conv depth is
        roughly ``2 * depth + 1`` (including the stem).
    use_residual : bool
        Passed straight through to every block. ``True`` -> ResNet-style,
        ``False`` -> plain network.
    use_bn : bool
        Whether the blocks use BatchNorm.
    width : int
        Channel count carried through the trunk.
    num_classes : int
    """

    def __init__(self, depth: int = 20, use_residual: bool = False,
                 use_bn: bool = True, width: int = 32, num_classes: int = 10):
        super().__init__()
        self.depth = depth
        self.use_residual = use_residual
        self.use_bn = use_bn

        # Stem: lift to ``width`` channels and downsample once to keep the deep
        # trunk affordable at 16x16.
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1, bias=not use_bn),
            nn.BatchNorm2d(width) if use_bn else nn.Identity(),
            nn.GELU(), # nn.ReLU(inplace=True) -> nn.GELU()
            nn.MaxPool2d(2),  # 32x32 -> 16x16
        )

        self.blocks = nn.ModuleList([
            BuildingBlock(width, use_residual=use_residual, use_bn=use_bn)
            for _ in range(depth)
        ])

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(width, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)

def build_model(model: str, depth: int, use_bn: bool = True,
                width: int = 32, num_classes: int = 10) -> ConfigurableNet:
    """Factory: ``model`` is ``"plain"`` or ``"resnet"``."""
    if model not in ("plain", "resnet"):
        raise ValueError(f"Unknown model '{model}', expected 'plain' or 'resnet'.")
    use_residual = model == "resnet"
    return ConfigurableNet(
        depth=depth,
        use_residual=use_residual,
        use_bn=use_bn,
        width=width,
        num_classes=num_classes,
    )

if __name__ == '__main__':
    model = build_model("resnet", depth=20, width=32, num_classes=10, use_bn=False)
    # summary(model, input_size=(1, 3, 32, 32))
    pass
