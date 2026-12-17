from .dncnn import DnCNN
from .unet import UNet


def build_model(checkpoint):
    """Create a model from checkpoint metadata; older checkpoints default to DnCNN."""
    if checkpoint.get("model_type", "dncnn") == "unet":
        return UNet(base_channels=checkpoint.get("base_channels", 32))
    return DnCNN(depth=checkpoint.get("depth", 17), channels=checkpoint.get("channels", 48))


__all__ = ["DnCNN", "UNet", "build_model"]
