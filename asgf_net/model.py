"""Public model interface for ASGF-Net."""

from .models_E5_ablation import E5Ablation


class ASGFNet(E5Ablation):
    """Classify paired CFP and OCT images with the full ASGF-Net architecture.

    Pass two RGB tensors shaped [batch, 3, height, width], with CFP first.
    The default output has shape [batch, num_classes] and contains raw logits.
    Set pretrained=True to initialize the ResNet18 encoders with ImageNet weights.
    """

    def __init__(self, num_classes: int = 4, *, pretrained: bool = False):
        super().__init__(experiment="FULL_E5", num_classes=num_classes, pretrained=pretrained)
